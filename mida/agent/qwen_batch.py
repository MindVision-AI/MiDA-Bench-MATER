"""Batch encoded Qwen requests with left padding and per-row stopping."""
from copy import deepcopy
from pathlib import Path
import time, traceback

from mida.agent.qwen_generation import _digest, _new_json, _new_text, _now
from mida.agent.token_budget import MAX_NEW_TOKENS, encode_request

from mida.agent.token_stop import TensorRowBoundary
SEQUENCE_KEYS = {'input_ids', 'attention_mask', 'mm_token_type_ids', 'token_type_ids'}
IMAGE_KEYS = {'pixel_values', 'image_grid_thw'}


def collate(encoded, pad_token_id):
    """Collate processor tensors in sample order."""
    import torch
    assert 1 <= len(encoded) <= 4
    assert type(pad_token_id) is int and pad_token_id >= 0
    keys = set(encoded[0])
    assert {'input_ids', 'attention_mask'} <= keys <= SEQUENCE_KEYS | IMAGE_KEYS
    assert all(set(e) == keys for e in encoded)
    assert not (keys & IMAGE_KEYS) or IMAGE_KEYS <= keys
    lengths = [int(e['input_ids'].shape[1]) for e in encoded]
    width = max(lengths)
    batch = {}
    for key in sorted(keys & SEQUENCE_KEYS):
        v = encoded[0][key]
        padded = v.new_full((len(encoded), width), pad_token_id if key == 'input_ids' else 0)
        for i, (e, n) in enumerate(zip(encoded, lengths)):
            assert e[key].shape == (1, n) and e[key].dtype == v.dtype
            assert bool((e['attention_mask'] == 1).all())
            padded[i, width-n:] = e[key][0]
        batch[key] = padded
    for key in sorted(keys & IMAGE_KEYS):
        batch[key] = torch.cat([e[key] for e in encoded], dim=0)
    for i, (e, n) in enumerate(zip(encoded, lengths)):
        for key in keys & SEQUENCE_KEYS:
            assert torch.equal(batch[key][i, width-n:], e[key][0])
    if IMAGE_KEYS <= keys:
        for e in encoded:
            assert e['image_grid_thw'].ndim == 2 and e['image_grid_thw'].shape[1] == 3
            assert int(e['image_grid_thw'].prod(dim=1).sum()) == e['pixel_values'].shape[0]
    return batch, lengths


def trim_output(ids, boundary_length, eos_ids):
    """Drop only generated padding AFTER the first genuine row stop."""
    limits = [(i+1, 'eos') for i, token in enumerate(ids) if token in eos_ids]
    if boundary_length is not None:
        limits.append((boundary_length, 'tool_call_boundary'))
    if limits:
        n, reason = min(limits, key=lambda v: v[0])
        return ids[:n], reason
    assert len(ids) <= MAX_NEW_TOKENS
    return ids, 'max_new_tokens' if len(ids) == MAX_NEW_TOKENS else 'other_early_stop'


class BatchGenerator:
    def __init__(self, delegate, output):
        self.g = delegate
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.contract = deepcopy(delegate.contract)
        self.contract['batch_transport'] = {
            'maximum_batch_size': 4, 'padding_side': 'left',
            'exact_unpadded_prefixes': True, 'per_row_tool_boundary_stop': True,
            'identical_decode_parameters': True,
            'bitwise_batch1_output_equivalence_not_assumed': True,
            'seconds_accounting': 'equal share of actual batch GPU generation seconds',
        }
        self.counter = 0

    def generate_many(self, requests, folders):
        from transformers import StoppingCriteriaList
        from mida.agent.decode_settings import validate_model_inputs_before_attempt
        assert 1 <= len(requests) == len(folders) <= 4
        g, torch = self.g, self.g.torch
        stamp = self.counter; self.counter += 1
        group = self.output / f'batch_{stamp:06d}'; group.mkdir(exist_ok=False)
        folders = [Path(p) for p in folders]
        attempted = False; started = time.monotonic()
        try:
            encoded, details = [], []
            for request, folder in zip(requests, folders):
                folder.mkdir(parents=True, exist_ok=False)
                _new_json(folder/'CALL_CLAIM.json', {'started_at_utc': _now(),
                    'request_sha256': _digest(request), 'batch_path': str(group), 'automatic_retry': False})
                _new_json(folder/'REQUEST.json', request)
                inputs, info = encode_request(request, g.registry, g.processor, g.asset_root)
                encoded.append(inputs); details.append(info)
                _new_json(folder/'INPUT.json', {k:v for k,v in info.items() if k != 'rendered_text'})
                _new_text(folder/'PROMPT.txt', info['rendered_text'])
                _new_json(folder/'GENERATION_CONFIG.json', self.contract)
            pad = g.safe_kwargs['generation_config'].pad_token_id
            if pad is None: pad = g.processor.tokenizer.pad_token_id
            batch, lengths = collate(encoded, pad)
            width = batch['input_ids'].shape[1]
            safe, audit = g._checked_greedy_kwargs(g.model, g._requested_config)
            assert audit == g.contract['effective_greedy_audit']
            assert safe['generation_config'].to_dict() == g.contract['effective_generation_config']
            moved = {k:v.to(g.device) for k,v in batch.items()}
            valid = validate_model_inputs_before_attempt(g.model, moved, safe)
            _new_json(group/'INPUT_AUDIT.json', {'batch_size':len(requests), 'width':width,
                'unpadded_lengths':lengths, 'request_sha256':[d['request_sha256'] for d in details],
                'input_ids':batch['input_ids'].tolist(), 'attention_mask':batch['attention_mask'].tolist(),
                'image_grid_thw':batch.get('image_grid_thw',torch.empty(0)).tolist(),
                'validation':valid, 'exact_unpadded_prefixes':True})
            boundary = TensorRowBoundary(g.processor.tokenizer, width, len(requests))
            g._synchronize(); torch.cuda.reset_peak_memory_stats(g.device)
            for folder, info in zip(folders, details):
                _new_json(folder/'MODEL_ATTEMPT.json', {'started_at_utc':_now(),
                    'request_sha256':info['request_sha256'], 'input_tokens':info['input_tokens'],
                    'batch_size':len(requests), 'batch_path':str(group), 'automatic_retry':False})
            attempted = True; tick = time.monotonic()
            with torch.inference_mode():
                output = g.model.generate(**moved, **safe, stopping_criteria=StoppingCriteriaList([boundary]))
            g._synchronize(); seconds = time.monotonic()-tick
            seq = output.sequences if hasattr(output,'sequences') else output
            all_ids = seq.tolist()
            _new_json(group/'RAW_BATCH_OUTPUT_IDS.json', {'token_ids':all_ids})
            metrics = {'batch_size':len(requests), 'batch_generate_seconds':seconds,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(g.device),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(g.device),
                'actual_model_generate_invocations':1, 'sample_generation_calls':len(requests),
                'padding_tokens':sum(width-n for n in lengths), 'time':_now()}
            results = []
            for i, (folder, info, n) in enumerate(zip(folders, details, lengths)):
                full = all_ids[i]
                assert full[:width] == batch['input_ids'][i].tolist()
                assert full[width-n:width] == info['input_ids']
                ids, reason = trim_output(full[width:], boundary.lengths[i], g.eos_ids)
                text = g.processor.tokenizer.decode(ids, skip_special_tokens=False)
                _new_json(folder/'FULL_OUTPUT_IDS.json', {'token_ids':full,
                    'includes_processed_input_prefix':True, 'left_padding_tokens':width-n,
                    'generated_tail_padding_tokens':len(full)-width-len(ids)})
                result = {'text':text, 'output_ids':ids,
                    'input_tokens':n, 'output_tokens':len(ids), 'stop_reason':reason,
                    'token_limit_reached':reason=='max_new_tokens', 'truncated':reason=='max_new_tokens',
                    'seconds':seconds/len(requests), 'batch_generate_seconds':seconds,
                    'total_seconds':time.monotonic()-started, 'batch_size':len(requests),
                    'batch_path':str(group), 'batch_row':i, 'generation_calls':1,
                    'model_id':g.contract['model_id'], 'model_revision':g.contract['model_revision'],
                    'request_sha256':info['request_sha256'], 'contract_sha256':_digest(self.contract),
                    'automatic_retry':False, 'training_updates':0}
                _new_json(folder/'GENERATION.json',result); _new_text(folder/'RAW.txt',text)
                results.append(result)
            _new_json(group/'COMPLETION.json',metrics)
            return results
        except BaseException as exc:
            value = {'error':str(exc), 'traceback':traceback.format_exc(),
                'model_generate_attempted':attempted, 'automatic_retry':False}
            _new_json(group/'FAILURE.json',value)
            for folder in folders:
                if folder.exists() and not (folder/'FAILURE.json').exists():_new_json(folder/'FAILURE.json',value)
            raise
