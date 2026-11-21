"""Intern-Decision loading, batching and supervision for MATER."""
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

from mida.paths import sha

_WORKER_ENCODER = None


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_new(path, obj, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        if jsonl:
            for row in obj:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")


def checkpoint_inventory(path, revision):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("model_type") != "qwen3_5":
        raise ValueError("Intern-Decision requires Qwen3.5; do not silently use Qwen3-VL")
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    files = {"config.json", "tokenizer.json", "model.safetensors.index.json", "chat_template.jinja",
             "preprocessor_config.json", *weight_map.values()}
    result = {}
    for name in sorted(files):
        if Path(name).name != name:
            raise ValueError("Invalid checkpoint filename")
        metadata = path / ".cache/huggingface/download" / (name + ".metadata")
        if not metadata.is_file() or metadata.read_text().splitlines()[0] != revision:
            raise ValueError("Missing/mismatched pinned HF revision: " + name)
        result[name] = sha(path / name)
    return result


def inject_lora(model, cfg):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class LowRankLinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.in_features, self.out_features = base.in_features, base.out_features
            rank = cfg["rank"]
            self.scale = cfg["alpha"] / rank
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        @property
        def weight(self):
            return self.base.weight

        def forward(self, x):
            result = self.base(x)
            update = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
            return result + update.to(result.dtype)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    names = [name for name, module in model.named_modules()
             if ".language_model." in name and isinstance(module, nn.Linear)
             and any(name.endswith("." + target) for target in cfg["targets"])]
    if not names:
        raise ValueError("No compatible Qwen3.5 language projections")
    for name in names:
        parent, leaf = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        setattr(module, leaf, LowRankLinear(getattr(module, leaf)))
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if any(".language_model." not in name or ".lora_" not in name for name, _ in parameters):
        raise ValueError("Non-language adapter parameter was unfrozen")
    return parameters, names


def setup(args, cfg, device):
    import torch
    sys.path.insert(0, str(args.upstream.resolve()))
    from src.inference.engine import DecisionEngine
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = DecisionEngine(checkpoint=str(args.checkpoint), backend="hf", device=device,
                            dtype="bfloat16", attn_implementation="sdpa",
                            max_length=cfg["inference"]["max_input_tokens"])
    torch.manual_seed(cfg["seed"])
    trainable, modules = inject_lora(engine.backend.model, cfg["lora"])
    model = engine.backend.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.model.visual.eval()
    return engine, trainable, modules


def adapter_fingerprint(trainable):
    digest = hashlib.sha256()
    for name, parameter in trainable:
        digest.update(name.encode())
        digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def collate(encoded, pad_token_id):
    """Each source row is unchanged; padding never substitutes for a native label."""
    import torch
    from torch.nn import functional as F
    if not encoded or pad_token_id is None:
        raise ValueError("Missing encoded rows/pad ID")
    batches = [x[1] for x in encoded]
    keys = set(batches[0])
    sequence = {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}
    visual = {"pixel_values", "image_grid_thw"}
    if not keys <= sequence | visual or not {"input_ids", "attention_mask"} <= keys:
        raise ValueError("Unsupported processor keys: " + str(keys))
    if any(set(b) != keys for b in batches):
        raise ValueError("Inconsistent visual processor keys")
    lengths = [b["input_ids"].shape[-1] for b in batches]
    maximum = max(lengths)
    packed = {}
    for key in keys:
        if key in visual:
            packed[key] = torch.cat([b[key] for b in batches], dim=0)
        else:
            if any(b[key].shape != (1, length) for b, length in zip(batches, lengths)):
                raise ValueError("Sequence tensor alignment mismatch")
            value = pad_token_id if key == "input_ids" else 0
            packed[key] = torch.cat([F.pad(b[key], (0, maximum-length), value=value)
                                     for b, length in zip(batches, lengths)], dim=0)
    positions = [x[2].long() for x in encoded]
    union = torch.unique(torch.cat(positions), sorted=True)
    indices = [torch.searchsorted(union, p) for p in positions]
    for i, (batch, length) in enumerate(zip(batches, lengths)):
        if not torch.equal(packed["input_ids"][i, :length], batch["input_ids"][0]):
            raise ValueError("Native token row changed")
        if packed["attention_mask"][i, length:].any() or (positions[i] >= length).any():
            raise ValueError("Padding or marker alignment mismatch")
    return packed, union, indices


def cpu_encoder(checkpoint, upstream, max_length):
    """Use the exact upstream encoder, without loading model weights or CUDA."""
    sys.path.insert(0, str(Path(upstream).resolve()))
    from transformers import AutoProcessor, AutoTokenizer
    from src.inference.hf_backend import HFBackend
    from src.inputs.schema import DECISION_TOKEN
    backend = HFBackend.__new__(HFBackend)
    backend.media_root = Path(".")
    backend.max_length = max_length
    backend.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if DECISION_TOKEN not in backend.tokenizer.get_added_vocab():
        raise ValueError("Decision tokenizer changed")
    backend.marker_id = backend.tokenizer.convert_tokens_to_ids(DECISION_TOKEN)
    backend.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    backend.processor.tokenizer = backend.tokenizer
    return backend


class EncodedDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if _WORKER_ENCODER is None:
            raise RuntimeError("CPU worker was not initialized")
        row = self.rows[index]
        start = time.perf_counter()
        encoded = _WORKER_ENCODER.encode(row)
        return {"id": row["id"], "encoded": encoded,
                "encode_seconds": time.perf_counter() - start}


def identity_collate(entries):
    return entries


def sum_rank_gradients(parameters, world_size):
    """Ranks with no real scene contribute zero gradients, never fake examples."""
    import torch
    import torch.distributed as dist
    if not parameters or any(p.dtype != torch.float32 for p in parameters):
        raise ValueError("Expected existing FP32 LoRA parameters")
    if world_size == 1:
        return
    if not dist.is_initialized() or dist.get_world_size() != world_size:
        raise ValueError("Replica process group mismatch")
    gradient = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                          for p in parameters])
    dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
    offset = 0
    for parameter in parameters:
        size = parameter.numel()
        parameter.grad = gradient[offset:offset + size].view_as(parameter).clone()
        offset += size


def batch_plan(ids, lengths, seed, epoch):
    if not ids or len(ids) != len(set(ids)) or any(lengths[key] <= 0 for key in ids):
        raise ValueError('Invalid unique TRAIN identities/lengths')
    shuffled = list(ids)
    random.Random(seed + epoch).shuffle(shuffled)
    batches = []
    # 240 is a multiple of 24, so only the final bucket has a partial batch.
    for start in range(0, len(shuffled), 240):
        bucket = sorted(shuffled[start:start + 240], key=lambda key: -lengths[key])
        batches.extend(bucket[offset:offset + 24] for offset in range(0, len(bucket), 24))
    random.Random(seed + epoch + 100000).shuffle(batches)
    if any(len(batch) < 3 for batch in batches):
        raise ValueError('An empty replica is not authorized')
    return [{'step': index + 1, 'ids': batch, 'denominator': len(batch),
             'rank_ids': [batch[rank::3] for rank in range(3)]}
            for index, batch in enumerate(batches)]


def mean_loss_scale(global_real_count):
    if not 3 <= global_real_count <= 24:
        raise ValueError('Unexpected global scene count')
    # Each rank uses summed row loss / actual GLOBAL count; all_reduce uses SUM.
    return 1.0 / global_real_count


def configure_processor(backend, contract):
    processor = backend.processor.image_processor
    processor.size = {'longest_edge': contract['per_image_max_pixels'],
                      'shortest_edge': contract['per_image_min_pixels']}
    # Recorded compatibility aliases; size is authoritative in this pinned runtime.
    processor.max_pixels = contract['per_image_max_pixels']
    processor.min_pixels = contract['per_image_min_pixels']


def initialize(worker_id, checkpoint, upstream, max_length, contract):
    import torch
    global _WORKER_ENCODER
    torch.set_num_threads(1)
    encoder = cpu_encoder(checkpoint, upstream, max_length)
    configure_processor(encoder, contract)
    _WORKER_ENCODER = encoder


def loader(rows, batches, args, cfg):
    import torch
    index = {r['id']: i for i, r in enumerate(rows)}
    if len(index) != len(rows): raise ValueError('Duplicate request ID')
    return torch.utils.data.DataLoader(EncodedDataset(rows),
        batch_sampler=[[index[k] for k in batch] for batch in batches],
        num_workers=4, worker_init_fn=partial(initialize, checkpoint=str(args.checkpoint),
            upstream=str(args.upstream), max_length=cfg['inference']['max_input_tokens'], contract=cfg['processor_contract']),
        collate_fn=identity_collate, multiprocessing_context='spawn', persistent_workers=True,
        prefetch_factor=2, pin_memory=False)


def known_slots(compiled, request, linkage):
    targets = request.get('targets', {})
    if not targets or not set(targets) <= set(compiled.fields) or set(compiled.targets) != set(targets):
        raise ValueError('UNKNOWN target leakage or incomplete known mask')
    if set(linkage) != set(compiled.fields): raise ValueError('Roster/linkage mismatch')
    return [(i, field, linkage[field], targets[field]['label']) for i, field in enumerate(compiled.fields) if field in targets]


def masked_loss(logits, compiled, request, linkage, tokenizer, cfg):
    import torch
    from torch.nn import functional as F
    if logits.shape[0] != len(cfg['task_order']): raise ValueError('Six readouts required')
    terms = []
    for i, field, task, label in known_slots(compiled, request, linkage):
        if task not in cfg['directly_supervised_tasks'] or label not in ('no', 'yes'):
            raise ValueError('Unqualified diagnostic supervision')
        ids = [tokenizer.encode(s, add_special_tokens=False) for s in compiled.symbols[field]]
        if len(ids) != 2 or any(len(x) != 1 for x in ids): raise ValueError('Invalid binary symbol tokens')
        pair = [x[0] for x in ids]; target = compiled.symbols[field].index(compiled.targets[field])
        full = F.cross_entropy(logits[i:i+1].float(), torch.tensor([pair[target]], device=logits.device))
        binary = F.cross_entropy(logits[i, pair][None].float(), torch.tensor([target], device=logits.device))
        terms.append((full+cfg['training']['binary_ce_weight']*binary)*cfg['supervision']['all_tasks']['weights'][task][label])
    return torch.stack(terms).sum()


def batch_loss(engine, ids, encoded, mapping, linkage, cfg, device):
    import torch
    from src.inputs.schema import compile_row
    if not 1 <= len(ids) <= 8 or len(ids) != len(encoded): raise ValueError('PerGPUbatch8 contract changed')
    compiled = [compile_row(mapping[k]) for k in ids]
    for c, item in zip(compiled, encoded):
        if c.messages != item[0].messages: raise ValueError('Targets changed causal input')
    batch, union, indices = collate(encoded, engine.tokenizer.pad_token_id)
    logits = engine.backend.model(**{k:v.to(device) for k,v in batch.items()}, use_cache=False,
                                  logits_to_keep=union.to(device)).logits
    losses = [masked_loss(logits[i].index_select(0, index.to(device)), c, mapping[k], linkage,
                          engine.tokenizer, cfg) for i,(k,c,index) in enumerate(zip(ids,compiled,indices))]
    return torch.stack(losses).sum(), {'batch_size': len(ids), 'max_tokens': batch['input_ids'].shape[-1],
        'known_slots': sum(len(mapping[k]['targets']) for k in ids), 'all_probe_slots': len(ids)*6}
