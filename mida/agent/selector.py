"""Single-GPU inference using the original six typed readouts."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from mida.paths import ROOT, read, save, resolve, sha
from mida.data import load_bundle
from mida.agent.prompts import TASKS
from mida.training.selector_runtime import checkpoint_inventory, collate, configure_processor, setup


def load_adapter(trainable, adapter):
    """Only copy an exact finite LoRA tensor map; no model/object pickle loading."""
    import torch
    expected = dict(trainable)
    if not expected or any(not name.endswith(('.lora_A', '.lora_B')) for name in expected):
        raise ValueError('Only named LoRA parameters may be modified')
    saved = torch.load(adapter, map_location='cpu', weights_only=True)
    if not isinstance(saved, dict) or set(saved) != set(expected):
        raise ValueError('Saved LAST adapter named parameters differ')
    for name, parameter in trainable:
        tensor = saved[name]
        if (not torch.is_tensor(tensor) or tuple(tensor.shape) != tuple(parameter.shape)
                or not tensor.is_floating_point() or tensor.dtype != parameter.dtype
                or not torch.isfinite(tensor).all()):
            raise ValueError('Invalid LAST adapter tensor: ' + name)
    with torch.no_grad():
        for name, parameter in trainable:
            parameter.copy_(saved[name].to(device=parameter.device))


def batch_predict(engine, entries):
    import torch
    encoded = [entry['encoded'] for entry in entries]
    if not 1 <= len(encoded) <= 8 or any(item[0].targets for item in encoded):
        raise ValueError('Only targetless batch1..8 is allowed')
    packed, union, indices = collate(encoded, engine.tokenizer.pad_token_id)
    torch.cuda.synchronize()
    started = time.perf_counter()
    answers_by_row = []
    with torch.inference_mode():
        output = engine.backend.model(**{key: value.to('cuda:0') for key, value in packed.items()},
                                      use_cache=False, logits_to_keep=union.to('cuda:0')).logits
        for row_index, (compiled, _, _) in enumerate(encoded):
            logits = output[row_index].index_select(0, indices[row_index].to('cuda:0'))
            answers = {}
            for j, field in enumerate(compiled.fields):
                tokens = [engine.tokenizer.encode(symbol, add_special_tokens=False)
                          for symbol in compiled.symbols[field]]
                if len(tokens) != 2 or any(len(token) != 1 for token in tokens):
                    raise ValueError('Invalid binary marker symbols')
                probabilities = torch.softmax(logits[j, [token[0] for token in tokens]].float(), -1).cpu().tolist()
                answers[field] = {'type': 'noul', 'probabilities': {'no': probabilities[0], 'yes': probabilities[1]},
                                  'noul': probabilities[1], 'confidence': max(probabilities)}
            answers_by_row.append(answers)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return [{'answers': answers, 'usage': {'input_tokens': encoded[i][1]['input_ids'].shape[-1],
              'output_tokens': len(answers)}, 'timing': {'inference_ms': 1000 * seconds / len(entries),
              'timing_kind': 'amortized_batch_compute_not_single_request_latency'}}
            for i, answers in enumerate(answers_by_row)], seconds


def paper_batch_indices(sizes):
    """Recreate the paper's three ordered partitions on one CUDA device."""
    for rank in range(3):
        assigned = sorted(range(rank, len(sizes), 3), key=lambda i: (-sizes[i][1], sizes[i][0]))
        for start in range(0, len(assigned), 8):
            yield assigned[start:start + 8]


def run(manifest_path,config_path,output, *, paper_batches=False):
    manifest,root,episodes=load_bundle(manifest_path)
    path=Path(config_path).resolve();cfg=read(path)
    protocol=read(ROOT/'configs/training/selector.json')
    args=SimpleNamespace(upstream=resolve(cfg['upstream'],path.parent),checkpoint=resolve(cfg['checkpoint'],path.parent))
    adapter=resolve(cfg['adapter'],path.parent)
    if sha(adapter)!=cfg['adapter_sha256']:
        raise ValueError('Selector adapter checksum mismatch')
    inventory=checkpoint_inventory(args.checkpoint,protocol['model_revision'])
    commit=subprocess.run(['git','-C',str(args.upstream),'rev-parse','HEAD'],
                          check=True,capture_output=True,text=True).stdout.strip()
    if commit!=protocol['upstream_commit']:
        raise ValueError('Intern-Decision upstream commit mismatch')
    subprocess.run(['git','-C',str(args.upstream),'diff','--quiet','HEAD','--','src'],check=True)
    # Original batch_predict uses one visible CUDA device and the cuda:0 alias.
    import torch
    if torch.cuda.device_count()!=1:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one GPU')
    engine,params,_=setup(args,protocol,'cuda:0')
    configure_processor(engine.backend,protocol['processor_contract'])
    load_adapter(params, adapter)
    engine.backend.model.gradient_checkpointing_disable()
    engine.backend.model.requires_grad_(False).eval()
    backend = engine.backend
    inputs = [read(resolve(e['selector_input'],root)) for e in episodes]
    if paper_batches:
        sizes = [(inp['id'], backend.encode(inp)[1]['input_ids'].shape[-1]) for inp in inputs]
        batches = list(paper_batch_indices(sizes))
    else:
        batches = [[i] for i in range(len(episodes))]
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False)
    save(dest/'BATCH_PLAN.json', [[episodes[i]['case_id'] for i in batch] for batch in batches])
    save(dest/'INPUT_LOCK.json',{'manifest_sha256':sha(manifest_path),'config_sha256':sha(path),
         'adapter_sha256':sha(adapter),'checkpoint_sha256':inventory,'upstream_commit':commit,
         'batch_mode':'paper' if paper_batches else 'single',
         'batch_plan_sha256':sha(dest/'BATCH_PLAN.json')})
    mapping=cfg['task_fields']
    completed = 0
    with (dest/'predictions.jsonl').open('x') as stream:
        for indices in batches:
            entries = [{'encoded':backend.encode(inputs[i])} for i in indices]
            for entry in entries:
                compiled = entry['encoded'][0]
                if len(compiled.fields)!=6 or compiled.targets:
                    raise ValueError('Expected six answer-free decision positions')
                if set(mapping)!=set(TASKS) or set(mapping.values())!=set(compiled.fields):
                    raise ValueError('Task/readout mapping mismatch')
            predictions,_=batch_predict(engine,entries)
            for i,pred in zip(indices,predictions):
                probs={t:pred['answers'][mapping[t]]['probabilities']['yes'] for t in TASKS}
                decisions={t:'yes' if probs[t]>0.5 else 'no' for t in TASKS}
                value={'case_id':episodes[i]['case_id'],'gate':{'status':'valid','decisions':decisions,
                    'tasks':[t for t in TASKS if decisions[t]=='yes'],'source':'typed_selector'},'probabilities':probs}
                stream.write(json.dumps(value)+'\n')
            stream.flush()
            completed += len(indices)
            print(json.dumps({'completed':completed,'total':len(episodes)}),flush=True)
    save(dest/'COMPLETION.json',{'scenes':len(episodes),'status':'selection_complete_not_scored'})


def main():
    p=argparse.ArgumentParser(description="Typed Selector inference; one visible CUDA GPU.")
    p.add_argument('--manifest',required=True)
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--paper-batches',action='store_true',
                   help='Recreate the paper partitioning on the original ordered evaluation manifest')
    a=p.parse_args();run(a.manifest,a.config,a.output,paper_batches=a.paper_batches)


if __name__ == "__main__":
    main()
