"""Once-only native six-task masked training; save epoch 4 LAST without evaluation.

The prepared namespace contains 1,359 TRAIN records only. The protected research
TEST is locked by the builder and is never parsed, encoded, inferred, or scored here.
"""
import argparse
from collections import Counter
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time
import traceback

from mida import protocol_ids
from mida.training.selector_runtime import (
    adapter_fingerprint, batch_loss, batch_plan, checkpoint_inventory,
    configure_processor, cpu_encoder, known_slots, loader,
    mean_loss_scale, read_rows, setup, sha, sum_rank_gradients, write_new,
)


VERSION = "selector_training"
PROTOCOL_NAMESPACE = "assessment_selection"
CHECKPOINT_SELECTION = 'fixed_final_epoch4_last'
TRAIN_RECORDS = 1359
EPOCHS = 4
STEPS_PER_EPOCH = 57
OPTIMIZER_UPDATES = 228
FORWARD_LIMITS = {'capacity': 1, 'distributed_smoke': 3, 'training': 684, 'total': 688}
REQUIRED_INPUTS = {
    'protocol.json', 'source_lock.json', 'train_requests.jsonl',
    'train_gold.jsonl', 'image_registry.jsonl',
}


def validate_protocol(cfg):
    """Validate the finite protocol without importing a tensor/model runtime."""
    if (cfg.get('model_id') != 'internlm/Intern-Decision-4B'
            or cfg.get('model_revision') != '0e5e6aa7d6d750e2b1504ba11a8136cb58aeb3cd'
            or cfg.get('train_rows') != TRAIN_RECORDS):
        raise ValueError('Pinned 4B model/current TRAIN1359 required')
    tasks = cfg['task_order']
    training = cfg['training']
    batching = cfg['batching']
    supported_protocols = (
        (VERSION, PROTOCOL_NAMESPACE),
        (protocol_ids.SELECTOR_TRAINING, protocol_ids.SELECTOR_NAMESPACE),
    )
    protocol = (cfg['version'], cfg.get('protocol_namespace'))
    if protocol not in supported_protocols or cfg['seed'] != 20261014:
        raise ValueError('Unexpected selector training protocol or seed')
    if (len(tasks) != 6 or len(set(tasks)) != 6
            or any('lava' in task.lower() for task in tasks)
            or cfg['directly_supervised_tasks'] != tasks
            or cfg.get('unsupervised_tasks', []) != []):
        raise ValueError('Exactly six directly supervised non-lava tasks required')
    if ('calibration' in cfg or cfg.get('no_calibration') is not True
            or cfg.get('no_checkpoint_selection_validation') is not True
            or cfg.get('protected_TEST_hashed_not_parsed') is not True
            or cfg.get('threshold') != 0.5):
        raise ValueError('Fixed 0.5/no-calibration/protected-TEST contract changed')
    if (training['epochs'] != EPOCHS or training['gradient_accumulation'] != 1
            or training['checkpoint_selection'] != CHECKPOINT_SELECTION
            or batching['global_batch_size'] != 24 or batching['per_gpu_batch_size'] != 8
            or batching['world_size'] != 3
            or batching.get('gradient_accumulation_steps', 1) != 1
            or cfg['expected_optimizer_updates'] != OPTIMIZER_UPDATES
            or cfg['logical_forward_limits'] != FORWARD_LIMITS):
        raise ValueError('Frozen 4-epoch batch8x3 LAST/forward budget changed')
    supervision = cfg['supervision']['all_tasks']
    if (set(supervision['weights']) != set(tasks)
            or set(supervision['counts']) != set(tasks)):
        raise ValueError('All six tasks require known-cell weights/counts')
    for task in tasks:
        for label in ('no', 'yes'):
            weight = supervision['weights'][task][label]
            count = supervision['counts'][task].get(label, 0)
            if (type(weight) not in (int, float) or not math.isfinite(weight)
                    or weight <= 0 or type(count) is not int or count <= 0):
                raise ValueError('Invalid native class weight/count')
    return cfg


def validate_training_metadata(rows, references, cfg):
    """Require 1-6 known labels, a shared six-field linkage and exact UNKNOWN mask."""
    tasks = cfg['task_order']
    ids = [row['id'] for row in rows]
    if (len(rows) != TRAIN_RECORDS or len(set(ids)) != TRAIN_RECORDS
            or [ref['id'] for ref in references] != ids):
        raise ValueError('Native TRAIN coverage/order changed')
    linkage = references[0]['linkage']
    if len(linkage) != 6 or list(linkage.values()) != tasks:
        raise ValueError('Six-task linkage/order changed')
    counts = {task: Counter() for task in tasks}
    for row, ref in zip(rows, references):
        labels = ref['labels']
        mask = ref['known_label_mask']
        if (ref['linkage'] != linkage or set(row['questions']) != set(linkage)
                or set(labels) != set(tasks) or set(mask) != set(tasks)):
            raise ValueError('Native TRAIN ontology/linkage mismatch')
        if any(label is not None and type(label) is not bool for label in labels.values()):
            raise ValueError('Native labels must be bool/null')
        if any(type(mask[task]) is not bool or mask[task] != (labels[task] is not None)
               for task in tasks):
            raise ValueError('UNKNOWN known-label mask changed')
        expected = {field: {'label': 'yes' if labels[task] else 'no'}
                    for field, task in linkage.items() if labels[task] is not None}
        if not 1 <= len(expected) <= 6 or row.get('targets') != expected:
            raise ValueError('TRAIN targets must match the 1-6 known cells exactly')
        for field, target in expected.items():
            counts[linkage[field]][target['label']] += 1
    actual_counts = {task: {label: counts[task][label] for label in ('no', 'yes')}
                     for task in tasks}
    if actual_counts != cfg['supervision']['all_tasks']['counts']:
        raise ValueError('Frozen native known-cell counts changed')
    return linkage


def validate_plans(plans, train_ids):
    """Check every actual TRAIN record once per epoch, including the real tail."""
    if len(plans) != EPOCHS or len(train_ids) != TRAIN_RECORDS or len(set(train_ids)) != TRAIN_RECORDS:
        raise ValueError('Invalid native training plan composition')
    expected = Counter(train_ids)
    for plan in plans:
        if len(plan) != STEPS_PER_EPOCH:
            raise ValueError('Native epoch must have 57 optimizer updates')
        seen = Counter()
        tails = 0
        for ordinal, step in enumerate(plan, 1):
            ids = step['ids']
            ranks = step['rank_ids']
            if (step['step'] != ordinal or step['denominator'] != len(ids)
                    or len(ids) not in (15, 24) or len(set(ids)) != len(ids)
                    or ranks != [ids[rank::3] for rank in range(3)]
                    or any(not 1 <= len(rank_ids) <= 8 for rank_ids in ranks)):
                raise ValueError('Native batch/rank/tail contract changed')
            tails += len(ids) == 15
            seen.update(ids)
        if seen != expected or tails != 1:
            raise ValueError('Native epoch lost/duplicated TRAIN records or tail')
    return plans


def validate_attempts(plans, rank_attempts, train_ids):
    """Pure metadata audit: no retries and exact three-rank presentation coverage."""
    validate_plans(plans, train_ids)
    expected_steps = [(epoch, step) for epoch, plan in enumerate(plans, 1) for step in plan]
    seen = Counter()
    if set(rank_attempts) != {0, 1, 2}:
        raise ValueError('All three training ranks required')
    for rank, attempts in rank_attempts.items():
        if len(attempts) != OPTIMIZER_UPDATES:
            raise ValueError('Missing/extra native training attempts')
        for ordinal, (attempt, (epoch, step)) in enumerate(zip(attempts, expected_steps), 1):
            if (attempt['ordinal'] != ordinal or attempt['epoch'] != epoch
                    or attempt['step'] != step['step']
                    or attempt['ids'] != step['rank_ids'][rank]
                    or attempt['global_ids'] != step['ids'] or attempt['attempt'] != 1):
                raise ValueError('Native training attempts changed/retried')
            seen.update((epoch, key) for key in attempt['ids'])
    if seen != Counter((epoch, key) for epoch in range(1, EPOCHS + 1) for key in train_ids):
        raise ValueError('TRAIN records not seen exactly once in each epoch')


def verify(args, images=True):
    root = args.output
    lock = json.loads((root / 'input_lock.json').read_text())
    if not REQUIRED_INPUTS <= set(lock):
        raise ValueError('Native prepared input lock incomplete')
    for name, digest in lock.items():
        path = Path(name)
        if (path.is_absolute() or '..' in path.parts
                or 'calibration' in name.lower() or 'eval' in name.lower()
                or 'test_gold' in name.lower()):
            raise ValueError('Non-TRAIN payload in native input lock')
        if sha(root / path) != digest:
            raise ValueError('Frozen native input changed: ' + name)
    cfg = validate_protocol(json.loads((root / 'protocol.json').read_text()))
    source_lock = json.loads((root / 'source_lock.json').read_text())
    package_root = Path(__file__).resolve().parents[2]
    source_names = {
        'mida/training/selector.py',
        'mida/training/selector_runtime.py',
        'mida/paths.py',
        'mida/protocol_ids.py',
    }
    if {name for name in source_lock if name.startswith('mida/')} != source_names:
        raise ValueError('Selector source lock must identify the published training sources')
    upstream_names = set()
    for name, digest in source_lock.items():
        if name in source_names:
            current = package_root / name
        elif name.startswith('upstream/'):
            tail = Path(name.removeprefix('upstream/'))
            if tail.is_absolute() or '..' in tail.parts:
                raise ValueError('Invalid upstream source lock path')
            current = args.upstream / tail
            upstream_names.add(tail.as_posix())
        else:
            raise ValueError('Unexpected selector source lock entry: ' + name)
        if sha(current) != digest:
            raise ValueError('Selector source changed: ' + name)
    if not {'src/inference/engine.py', 'src/inference/hf_backend.py', 'src/inputs/schema.py'} <= upstream_names:
        raise ValueError('Selector upstream source lock is incomplete')
    rows = read_rows(root / 'train_requests.jsonl')
    refs = read_rows(root / 'train_gold.jsonl')
    validate_training_metadata(rows, refs, cfg)
    registry = read_rows(root / 'image_registry.jsonl')
    if [row['id'] for row in registry] != [row['id'] for row in rows]:
        raise ValueError('Image registry must contain TRAIN records only')
    seen = {}
    for row, entry in zip(rows, registry):
        if row['images'] != [image['path'] for image in entry['images']]:
            raise ValueError('TRAIN image resolver/registry changed')
        for image in entry['images']:
            path, digest = image['path'], image['sha256']
            if path in seen and seen[path] != digest:
                raise ValueError('Conflicting TRAIN image hashes')
            if images and path not in seen and sha(path) != digest:
                raise ValueError('Input bytes changed: ' + path)
            seen[path] = digest
    inventory = checkpoint_inventory(args.checkpoint, cfg['model_revision'])
    return cfg, inventory


def preflight(args):
    write_new(args.output / 'PREFLIGHT_CLAIM.json', {
        'pid': os.getpid(), 'attempt': 1, 'automatic_retry': False,
    })
    cfg, inventory = verify(args)
    encoder = cpu_encoder(args.checkpoint, args.upstream, cfg['inference']['max_input_tokens'])
    configure_processor(encoder, cfg['processor_contract'])
    from src.inputs.schema import compile_row
    rows = read_rows(args.output / 'train_requests.jsonl')
    refs = read_rows(args.output / 'train_gold.jsonl')
    linkage = validate_training_metadata(rows, refs, cfg)
    mapping = {row['id']: row for row in rows}
    entries = []
    stream = loader(rows, [[row['id']] for row in rows], args, cfg)
    for ordinal, items in enumerate(stream):
        item = items[0]
        if ordinal >= len(rows) or item['id'] != rows[ordinal]['id']:
            raise ValueError('Preflight TRAIN coverage changed')
        compiled, batch, positions = item['encoded']
        row = mapping[item['id']]
        target = compile_row(row)
        plain = dict(row)
        plain.pop('targets')
        answer_free = compile_row(plain, include_targets=False)
        if (len(positions) != 6 or len(compiled.fields) != 6
                or target.messages != compiled.messages
                or target.messages != answer_free.messages):
            raise ValueError('Targets changed causal input or six readouts')
        if not 1 <= len(known_slots(target, row, linkage)) <= 6:
            raise ValueError('Compiled native known-cell mask changed')
        grids = batch.get('image_grid_thw')
        entries.append({
            'id': item['id'], 'tokens': batch['input_ids'].shape[-1],
            'positions': positions.tolist(),
            'image_grid_thw': grids.tolist() if grids is not None else None,
            'known_slots': len(row['targets']),
        })
        if (ordinal + 1) % 128 == 0:
            print(json.dumps({'stage': 'preflight', 'completed': ordinal + 1, 'total': len(rows)}), flush=True)
    del stream
    if len(entries) != TRAIN_RECORDS:
        raise ValueError('Preflight omitted TRAIN records')
    ids = [row['id'] for row in rows]
    lengths = {entry['id']: entry['tokens'] for entry in entries}
    plans = [batch_plan(ids, lengths, cfg['seed'], epoch) for epoch in range(EPOCHS)]
    validate_plans(plans, ids)
    write_new(args.output / 'training_plan.json', plans)
    write_new(args.output / 'PREFLIGHT_RECEIPT.json', {
        'status': 'passed', 'model_forwards': 0, 'checkpoint_sha256': inventory,
        'lengths': {'train_requests.jsonl': entries},
        'training_plan_sha256': sha(args.output / 'training_plan.json'),
        'smoke_ids': sorted(ids, key=lambda key: (-lengths[key], key))[:24],
        'processor_contract': cfg['processor_contract'], 'hash_verified_images': True,
        'no_truncation': True, 'no_calibration': True, 'no_evaluation': True,
        'automatic_retry': False,
    })


def checked_preflight(args, inventory):
    pre = json.loads((args.output / 'PREFLIGHT_RECEIPT.json').read_text())
    if (pre['status'] != 'passed' or pre['checkpoint_sha256'] != inventory
            or sha(args.output / 'training_plan.json') != pre['training_plan_sha256']
            or pre['no_calibration'] is not True or pre['no_evaluation'] is not True):
        raise ValueError('Preflight/model/plan gate failed')
    rows = read_rows(args.output / 'train_requests.jsonl')
    ids = [row['id'] for row in rows]
    validate_plans(json.loads((args.output / 'training_plan.json').read_text()), ids)
    lengths = pre['lengths']['train_requests.jsonl']
    if [entry['id'] for entry in lengths] != ids:
        raise ValueError('Preflight TRAIN token coverage changed')
    expected_smoke = [entry['id'] for entry in sorted(lengths, key=lambda entry: (-entry['tokens'], entry['id']))[:24]]
    if pre['smoke_ids'] != expected_smoke:
        raise ValueError('Predeclared native smoke IDs changed')
    return pre


def capacity(args):
    cfg, inventory = verify(args)
    pre = checked_preflight(args, inventory)
    dest = args.output / 'capacity'
    dest.mkdir(exist_ok=False)
    write_new(dest / 'claim.json', {'pid': os.getpid(), 'attempt': 1, 'automatic_retry': False})
    import torch
    engine, trainable, _ = setup(args, cfg, 'cuda:0')
    configure_processor(engine.backend, cfg['processor_contract'])
    ids = pre['smoke_ids'][:8]
    rows = read_rows(args.output / 'train_requests.jsonl')
    mapping = {row['id']: row for row in rows}
    linkage = read_rows(args.output / 'train_gold.jsonl')[0]['linkage']
    write_new(dest / 'attempt.json', {'ids': ids, 'model_forwards': 1, 'optimizer_updates': 0, 'attempt': 1})
    torch.cuda.reset_peak_memory_stats()
    loss, details = batch_loss(engine, ids, [engine.backend.encode(mapping[key]) for key in ids], mapping, linkage, cfg, 'cuda:0')
    (loss / 24).backward()
    norm = torch.nn.utils.clip_grad_norm_([parameter for _, parameter in trainable], cfg['training']['gradient_clip'], error_if_nonfinite=True)
    if not torch.isfinite(loss) or not torch.isfinite(norm) or norm <= 0:
        raise ValueError('Invalid native capacity loss/gradient')
    torch.cuda.synchronize()
    write_new(dest / 'completion.json', {
        'status': 'passed', 'model_forwards': 1, 'optimizer_updates': 0,
        'loss_sum': float(loss.detach()), 'gradient_norm': float(norm),
        'checkpoint_sha256': inventory, 'automatic_retry': False,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30, **details,
    })


def train(args):
    cfg, inventory = verify(args)
    pre = checked_preflight(args, inventory)
    cap = json.loads((args.output / 'capacity/completion.json').read_text())
    if (cap['status'] != 'passed' or cap['checkpoint_sha256'] != inventory
            or cap['model_forwards'] != 1 or cap['optimizer_updates'] != 0
            or cap['automatic_retry'] is not False):
        raise ValueError('Capacity/model gate failed')
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 3 or rank not in (0, 1, 2) or local_rank not in (0, 1, 2):
        raise ValueError('Exactly three synchronous replicas required')
    dest = args.output / 'run' / f'rank{rank}'
    dest.mkdir(parents=True, exist_ok=False)
    write_new(dest / 'claim.json', {
        'pid': os.getpid(), 'rank': rank, 'attempt': 1,
        'start_unix': time.time(), 'automatic_retry': False,
    })
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=10))
    try:
        device = f'cuda:{local_rank}'
        engine, trainable, modules = setup(args, cfg, device)
        configure_processor(engine.backend, cfg['processor_contract'])
        model = engine.backend.model
        parameters = [parameter for _, parameter in trainable]
        fingerprints = [None, None, None]
        dist.all_gather_object(fingerprints, adapter_fingerprint(trainable))
        if len(set(fingerprints)) != 1:
            raise ValueError('Initial fresh adapters differ')
        write_new(dest / 'manifest.json', {
            'protocol': cfg, 'checkpoint_sha256': inventory, 'rank': rank,
            'torch': torch.__version__, 'transformers': __import__('transformers').__version__,
            'adapter_modules': modules, 'initial_fingerprint': fingerprints[rank],
            'automatic_retry': False,
        })
        rows = read_rows(args.output / 'train_requests.jsonl')
        mapping = {row['id']: row for row in rows}
        linkage = read_rows(args.output / 'train_gold.jsonl')[0]['linkage']
        model.train()
        model.model.visual.eval()
        ids = pre['smoke_ids'][rank::3]
        write_new(dest / 'smoke_attempt.json', {
            'ids': ids, 'model_forwards': 1, 'optimizer_updates': 0, 'attempt': 1,
        })
        loss, _ = batch_loss(engine, ids, [engine.backend.encode(mapping[key]) for key in ids], mapping, linkage, cfg, device)
        (loss / 24).backward()
        sum_rank_gradients(parameters, 3)
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['training']['gradient_clip'], error_if_nonfinite=True)
        if not torch.isfinite(loss) or not torch.isfinite(norm) or norm <= 0:
            raise ValueError('Invalid native distributed smoke')
        write_new(dest / 'SMOKE_RECEIPT.json', {
            'status': 'passed', 'model_forwards': 1, 'optimizer_updates': 0,
            'gradient_norm': float(norm), 'automatic_retry': False,
        })
        model.zero_grad(set_to_none=True)
        optimizer = torch.optim.AdamW(parameters, lr=cfg['training']['learning_rate'], weight_decay=cfg['training']['weight_decay'])
        plans = json.loads((args.output / 'training_plan.json').read_text())
        validate_plans(plans, list(mapping))
        started = time.perf_counter()
        updates = presented = 0
        with (dest / 'training_attempts.jsonl').open('x') as attempts, (dest / 'training_curve.jsonl').open('x') as curve:
            for epoch, plan in enumerate(plans, 1):
                stream = loader(rows, [step['rank_ids'][rank] for step in plan], args, cfg)
                nsteps = 0
                for step, entries in zip(plan, stream):
                    ids = step['rank_ids'][rank]
                    if [entry['id'] for entry in entries] != ids or updates >= OPTIMIZER_UPDATES:
                        raise ValueError('Native training coverage/budget mismatch')
                    attempts.write(json.dumps({
                        'ordinal': updates + 1, 'epoch': epoch, 'step': step['step'],
                        'ids': ids, 'global_ids': step['ids'], 'attempt': 1,
                    }) + '\n')
                    attempts.flush()
                    optimizer.zero_grad(set_to_none=True)
                    loss, details = batch_loss(engine, ids, [entry['encoded'] for entry in entries], mapping, linkage, cfg, device)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite native loss')
                    (loss * mean_loss_scale(step['denominator'])).backward()
                    sum_rank_gradients(parameters, 3)
                    torch.nn.utils.clip_grad_norm_(parameters, cfg['training']['gradient_clip'], error_if_nonfinite=True)
                    optimizer.step()
                    updates += 1
                    presented += len(ids)
                    nsteps += 1
                    curve.write(json.dumps({'ordinal': updates, 'epoch': epoch, 'loss_sum': float(loss.detach()), **details}) + '\n')
                    curve.flush()
                    if rank == 0 and updates % 8 == 0:
                        print(json.dumps({
                            'stage': 'native_multitask_train', 'epoch': epoch,
                            'updates': updates, 'total_updates': OPTIMIZER_UPDATES,
                            'seconds': time.perf_counter() - started,
                        }), flush=True)
                del stream
                if nsteps != STEPS_PER_EPOCH:
                    raise ValueError('Incomplete native epoch')
                dist.all_gather_object(fingerprints, adapter_fingerprint(trainable))
                if len(set(fingerprints)) != 1:
                    raise ValueError('Native replicas diverged')
                write_new(dest / f'epoch_{epoch}.json', {
                    'epoch': epoch, 'updates': updates, 'fingerprint': fingerprints[rank],
                })
        if updates != OPTIMIZER_UPDATES:
            raise ValueError('Incomplete native training')
        if rank == 0:
            saved = args.output / 'run/train'
            saved.mkdir(exist_ok=False)
            torch.save({name: parameter.detach().cpu() for name, parameter in trainable}, saved / 'adapter.pt')
            write_new(saved / 'train_completion.json', {
                'status': 'complete', 'epochs': EPOCHS, 'last_epoch': EPOCHS,
                'optimizer_updates': updates, 'aggregate_training_forwards': 3 * updates,
                'adapter_sha256': sha(saved / 'adapter.pt'),
                'replica_adapter_fingerprints': fingerprints,
                'real_training_scene_presentations': TRAIN_RECORDS * EPOCHS,
                'seconds': time.perf_counter() - started,
                'checkpoint_selection': CHECKPOINT_SELECTION, 'validation_selection': False,
                'threshold': 0.5, 'no_calibration': True, 'no_evaluation': True,
                'automatic_retry': False,
            })
        dist.barrier()
        write_new(dest / 'completion.json', {
            'status': 'complete', 'optimizer_updates': updates,
            'rank_training_scene_presentations': presented,
            'rank_training_forwards': updates, 'smoke_forwards': 1,
            'no_calibration': True, 'no_evaluation': True, 'automatic_retry': False,
        })
        dist.barrier()
    finally:
        dist.destroy_process_group()


def validate_completion(args):
    cfg, inventory = verify(args)
    pre = checked_preflight(args, inventory)
    rows = read_rows(args.output / 'train_requests.jsonl')
    plans = json.loads((args.output / 'training_plan.json').read_text())
    attempts_by_rank = {}
    for rank in (0, 1, 2):
        dest = args.output / 'run' / f'rank{rank}'
        done = json.loads((dest / 'completion.json').read_text())
        smoke = json.loads((dest / 'SMOKE_RECEIPT.json').read_text())
        smoke_attempt = json.loads((dest / 'smoke_attempt.json').read_text())
        attempts_by_rank[rank] = read_rows(dest / 'training_attempts.jsonl')
        expected_presentations = sum(len(step['rank_ids'][rank]) for plan in plans for step in plan)
        if (done['status'] != 'complete' or done['optimizer_updates'] != OPTIMIZER_UPDATES
                or done['rank_training_forwards'] != OPTIMIZER_UPDATES
                or done['rank_training_scene_presentations'] != expected_presentations
                or done['smoke_forwards'] != 1 or done['automatic_retry'] is not False
                or done['no_calibration'] is not True or done['no_evaluation'] is not True):
            raise ValueError('Incomplete native training rank')
        if (smoke['status'] != 'passed' or smoke['optimizer_updates'] != 0
                or smoke['model_forwards'] != 1 or smoke['automatic_retry'] is not False
                or smoke_attempt['attempt'] != 1 or smoke_attempt['model_forwards'] != 1
                or smoke_attempt['optimizer_updates'] != 0
                or smoke_attempt['ids'] != pre['smoke_ids'][rank::3]):
            raise ValueError('Native smoke coverage/retry mismatch')
        for epoch in range(1, EPOCHS + 1):
            receipt = json.loads((dest / f'epoch_{epoch}.json').read_text())
            if receipt['epoch'] != epoch or receipt['updates'] != epoch * STEPS_PER_EPOCH:
                raise ValueError('Native epoch receipt coverage changed')
    validate_attempts(plans, attempts_by_rank, [row['id'] for row in rows])
    capacity_receipt = json.loads((args.output / 'capacity/completion.json').read_text())
    capacity_attempt = json.loads((args.output / 'capacity/attempt.json').read_text())
    if (capacity_receipt['status'] != 'passed' or capacity_receipt['model_forwards'] != 1
            or capacity_receipt['optimizer_updates'] != 0
            or capacity_receipt['checkpoint_sha256'] != inventory
            or capacity_receipt['automatic_retry'] is not False
            or capacity_attempt['attempt'] != 1 or capacity_attempt['model_forwards'] != 1
            or capacity_attempt['optimizer_updates'] != 0
            or capacity_attempt['ids'] != pre['smoke_ids'][:8]):
        raise ValueError('Native capacity coverage/retry mismatch')
    saved = args.output / 'run/train'
    done = json.loads((saved / 'train_completion.json').read_text())
    if (done['status'] != 'complete' or done['epochs'] != EPOCHS or done['last_epoch'] != EPOCHS
            or done['optimizer_updates'] != OPTIMIZER_UPDATES
            or done['aggregate_training_forwards'] != FORWARD_LIMITS['training']
            or done['real_training_scene_presentations'] != TRAIN_RECORDS * EPOCHS
            or done['adapter_sha256'] != sha(saved / 'adapter.pt')
            or len(done['replica_adapter_fingerprints']) != 3
            or len(set(done['replica_adapter_fingerprints'])) != 1
            or done['checkpoint_selection'] != CHECKPOINT_SELECTION
            or done['validation_selection'] is not False or done['automatic_retry'] is not False
            or done['threshold'] != 0.5 or done['no_calibration'] is not True
            or done['no_evaluation'] is not True):
        raise ValueError('Native LAST checkpoint coverage/integrity mismatch')
    for rank in (0, 1, 2):
        last = json.loads((args.output / 'run' / f'rank{rank}' / f'epoch_{EPOCHS}.json').read_text())
        if last['fingerprint'] != done['replica_adapter_fingerprints'][rank]:
            raise ValueError('Saved native adapter fingerprint is not epoch 4 LAST')
    write_new(args.output / 'TRAINING_VALIDATION_RECEIPT.json', {
        'status': 'passed', 'optimizer_updates': OPTIMIZER_UPDATES,
        'all1359_records_seen_once_each_epoch': True,
        'adapter_sha256': done['adapter_sha256'],
        'checkpoint_selection': CHECKPOINT_SELECTION,
        'logical_model_forwards': FORWARD_LIMITS['total'],
        'checkpoint_inventory_unchanged': inventory == pre['checkpoint_sha256'],
        'no_calibration': True, 'no_evaluation': True, 'automatic_retry': False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'capacity', 'train', 'validate_completion'))
    for name in ('output', 'upstream', 'checkpoint'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',
    )
    failure = args.output / f"failure_{args.stage}_{os.environ.get('RANK', 'single')}.json"
    if failure.exists():
        raise FileExistsError('Failed native stage is preserved; no retry in this namespace')
    try:
        globals()[args.stage](args)
    except Exception as exc:
        if not failure.exists():
            write_new(failure, {
                'error': str(exc), 'traceback': traceback.format_exc(),
                'automatic_retry': False, 'partial_outputs_preserved': True,
            })
        raise


if __name__ == '__main__':
    main()


