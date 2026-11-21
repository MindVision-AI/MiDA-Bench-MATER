"""Local executor generation and the report-review API client."""
from copy import deepcopy
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from mida.paths import read, resolve, save, sha


def make_generator(config_path, output):
    path = Path(config_path).resolve(); cfg=read(path)
    if cfg['kind'] != 'local':
        raise ValueError('The MATER executor requires a local model configuration')
    if not cfg.get('adapter') or not cfg.get('adapter_sha256'):
        raise ValueError('The MATER executor requires its trained LoRA adapter and SHA-256')
    root=path.parent
    adapter=resolve(cfg['adapter'],root)
    adapter_sha=sha(adapter)
    if adapter_sha!=cfg['adapter_sha256']:
        raise ValueError('Executor adapter checksum mismatch')
    registry=read(resolve(cfg['image_registry'],root))
    import torch
    from mida.agent.qwen_model import inject_fresh_language_lora
    from mida.agent.qwen_generation import LocalGenerator
    from mida.agent.token_budget import configure
    from mida.agent.final_only import BatchGenerator
    from mida.agent.batch_service import SafeBatchService
    g=LocalGenerator(resolve(cfg['model_root'],root),resolve(cfg['origin_lock'],root),registry,
                     device=cfg.get('device','cuda:0'))
    if adapter.suffix=='.safetensors':
        from safetensors.torch import load_file
        state=load_file(str(adapter),device='cpu')
    else:
        state=torch.load(adapter,map_location='cpu',weights_only=True)
    params,_=inject_fresh_language_lora(g.model,rank=16,alpha=32)
    if set(state)!=set(dict(params)):
        raise ValueError('Executor adapter parameter keys differ')
    with torch.no_grad():
        for name,p in params:
            s=state[name]
            if s.shape!=p.shape or s.dtype!=p.dtype or not torch.isfinite(s).all():
                raise ValueError('Invalid adapter tensor: '+name)
            p.copy_(s.to(p.device))
    g.model.requires_grad_(False).eval()
    g.contract['adapter']={'sha256':adapter_sha,'rank':16,'alpha':32}
    configure(g)
    return SafeBatchService(BatchGenerator(g,Path(output)/'batches'))


def audit_payload(payload):
    value = deepcopy(payload)
    for message in value.get('messages', value.get('input', [])):
        if isinstance(message.get('content'), list):
            for part in message['content']:
                if part.get('type') == 'image_url':
                    url = part['image_url']['url']
                    part['image_url']['url'] = '[IMAGE_DATA_SHA256:' + hashlib.sha256(url.encode()).hexdigest() + ']'
                if part.get('type') == 'input_image':
                    url = part['image_url']
                    part['image_url'] = '[IMAGE_DATA_SHA256:' + hashlib.sha256(url.encode()).hexdigest() + ']'
    return value


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


class APIClient:
    """Send one review request using credentials from the environment."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.endpoint=os.environ[cfg.get('endpoint_env','MIDA_API_ENDPOINT')]
        if not self.endpoint.startswith('https://'):
            raise ValueError('Use an explicit HTTPS chat/completions endpoint')
        self.key=os.environ[cfg.get('key_env','MIDA_API_KEY')]
        if not self.key:
            raise ValueError('Empty API credential')

    def post(self,payload,folder):
        payload=dict(payload)
        # Decoding parameters come from the explicit review configuration.
        for key in ('reasoning_effort','temperature'):
            payload.pop(key,None)
        params=self.cfg.get('parameters',{})
        allowed={'temperature','reasoning_effort','top_p','provider'}
        if set(params)-allowed:
            raise ValueError('Unsupported API parameter keys')
        payload.update(params)
        payload['model']=self.cfg['model']
        payload['max_completion_tokens']=2048
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        save(folder/'REQUEST_REDACTED.json',audit_payload(payload))
        request=urllib.request.Request(self.endpoint,data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'},method='POST')
        tick=time.monotonic()
        try:
            with urllib.request.build_opener(NoRedirect()).open(request,timeout=self.cfg.get('timeout_seconds',180)) as response:
                result=json.load(response)
        except urllib.error.HTTPError as exc:
            save(folder/'ERROR.json',{'kind':'HTTPError','status':exc.code,'automatic_retry':False})
            raise RuntimeError('API HTTP status '+str(exc.code)) from None
        except (urllib.error.URLError,TimeoutError):
            save(folder/'ERROR.json',{'kind':'connection_or_timeout','automatic_retry':False})
            raise RuntimeError('API connection or timeout failure') from None
        save(folder/'RESPONSE.json',result)
        return result,time.monotonic()-tick
