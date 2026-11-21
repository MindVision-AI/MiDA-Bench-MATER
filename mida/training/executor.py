"""Once-only three-GPU fresh Qwen3.5 B SFT for the admitted1099 teachers.

No old adapter, processor, downloader, evaluation or generation is invoked.
Three-rank token-normalized DDP, no duplicated/dropped tail records. Periodic
states are recovery artifacts only; model selection is fixed final epoch2.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import traceback

P = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from mida import protocol_ids
from mida.agent import qwen_model as runtime

VERSION = "executor_training"
CORPUS_SHA = "4c8c3ceb433a735e7e79ef5abf92fc7f399499d604da62234cc4b1aec8e0194c"
RECORDS, WORLD_SIZE = 1099, 3
CONFIG = {
    "model_id": runtime.MODEL_ID, "model_revision": runtime.REVISION,
    "records": 1099, "world_size": 3, "microbatch_per_gpu": 3,
    "gradient_accumulation": 1, "global_batch": 9, "epochs": 2,
    "optimizer_updates": 246, "record_presentations": 2198,
    "outer_training_forward_calls_max": 738,
    "order": "seeded_shuffle_length_buckets_96_then_shuffle_batches_no_sampling",
    "max_tokens": 16384, "min_pixels": 16384, "max_pixels": 262144,
    "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0,
    "learning_rate": 1e-4, "warmup_updates": 0, "lr_schedule": "constant",
    "weight_decay": 0.0, "adam_betas": [0.9, 0.999], "adam_eps": 1e-8,
    "max_grad_norm": 1.0, "loss_chunk_tokens": 64, "seed": 137,
    "precision": "bfloat16", "lora_precision": "float32", "attention": "sdpa",
    "gradient_checkpointing": "non_reentrant", "enable_thinking": False,
    "packing": False, "truncation": False,
    "loss_normalization": "actual_global_group_supervised_token_mean",
    "selection": "fixed_final_epoch2_only", "automatic_retry": False,
}
CODE_FILES = ("mida/training/executor.py", "mida/agent/qwen_model.py", "mida/paths.py", "mida/protocol_ids.py")
INPUTS = ("origin_lock", "corpus", "encoded_index", "encoding_metadata", "consistency_receipt")
SEQUENCE_KEYS = frozenset({"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"})
IMAGE_KEYS = frozenset({"pixel_values", "image_grid_thw"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=runtime._object_pairs)


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())


def log_row(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    stream.flush(); os.fsync(stream.fileno())


def _absolute(value):
    require(isinstance(value, str) and Path(value).is_absolute() and ".." not in Path(value).parts,
            "explicit_absolute_path_required")
    return Path(value)


def validate_manifest(manifest, verify_files=True):
    expected = {"version", "training_authorized", "model_root", *INPUTS, "code_sha256", "training"}
    require(isinstance(manifest, dict) and set(manifest) == expected, "exact_manifest_schema_required")
    require(manifest["version"] in (VERSION, protocol_ids.EXECUTOR_TRAINING) and manifest["training_authorized"] is True,
            "explicit_new_training_authorization_required")
    require(manifest["training"] == CONFIG, "fixed_two_epoch_three_rank_config_required")
    _absolute(manifest["model_root"])
    require(set(manifest["code_sha256"]) == set(CODE_FILES), "complete_exact_code_closure_required")
    for key in INPUTS:
        binding = manifest[key]
        require(isinstance(binding, dict) and set(binding) == {"path", "sha256"}, "exact_input_binding_required")
        _absolute(binding["path"])
        require(isinstance(binding["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", binding["sha256"]), "SHA_required")
        if verify_files:
            require(Path(binding["path"]).is_file() and not Path(binding["path"]).is_symlink()
                    and sha(binding["path"]) == binding["sha256"], "input_SHA_changed:" + key)
    require(manifest["corpus"]["sha256"] == CORPUS_SHA, "frozen_B1099_current_corpus_required")
    for name, expected_sha in manifest["code_sha256"].items():
        require(isinstance(expected_sha, str) and re.fullmatch(r"[0-9a-f]{64}", expected_sha), "code_SHA_required")
        if verify_files:
            require(sha(P / name) == expected_sha, "code_SHA_changed:" + name)
    return manifest


def metadata(path, expected_sha):
    path = _absolute(str(Path(path).absolute()))
    require(sha(path) == expected_sha, "manifest_SHA_changed")
    manifest = validate_manifest(read(path))
    records = [json.loads(line) for line in Path(manifest["corpus"]["path"]).read_text().splitlines() if line.strip()]
    entries = read(manifest["encoded_index"]["path"])
    require(isinstance(entries, list) and len(records) == len(entries) == RECORDS, "exact1099_required")
    ids = [r["id"] for r in records]
    require(len(set(ids)) == RECORDS and ids == [e["id"] for e in entries], "exact_ordered_unique1099_index_required")
    for record, entry in zip(records, entries):
        require(record["split"] in {"TRAIN", "TRAIN_AUX_B"} and record["lane"] == "fallible"
                and not record["case_id"].startswith("TEST") and record.get("sampling_weight", 1.0) == 1.0,
                "only_admitted_equal_weight_TRAIN_teachers")
        require(entry["case_id"] == record["case_id"] and entry["source_record_sha256"] == digest(record),
                "encoded_source_identity_changed")
        require(type(entry["tokens"]) is int and 1 <= entry["tokens"] <= 16384
                and type(entry["target_tokens"]) is int and 1 <= entry["target_tokens"] <= entry["tokens"],
                "actual_token_counts_required")
        _absolute(entry["encoded_path"])
        for key in ("sha256", "input_ids_sha256", "labels_sha256", "source_record_sha256"):
            require(isinstance(entry[key], str) and re.fullmatch(r"[0-9a-f]{64}", entry[key]), "encoded_hash_required")
    meta = read(manifest["encoding_metadata"]["path"])
    require(all(meta.get(k) == v for k, v in {
        "status": "passed", "records": RECORDS, "corpus_sha256": CORPUS_SHA,
        "encoded_index_sha256": manifest["encoded_index"]["sha256"],
        "model_id": runtime.MODEL_ID, "model_revision": runtime.REVISION,
        "truncated_records": 0, "nonassistant_targets": 0}.items()), "passed_exact_materialization_required")
    require(type(meta.get("pad_token_id")) is int and meta["pad_token_id"] >= 0
            and meta.get("padding_side") in {"left", "right"}, "actual_tokenizer_padding_metadata_required")
    receipt = read(manifest["consistency_receipt"]["path"])
    require(receipt.get("episodes") == RECORDS
            and receipt.get("all_teachers_have_provenance") is True
            and receipt.get("static_all_records_verified") is True
            and receipt.get("complete_teacher_calls") == 2017
            and receipt.get("corpus_sha256") == CORPUS_SHA
            and receipt.get("fresh_tool_replay_performed") is False,
            "current1099_static_and_inherited_provenance_receipt_required")
    runtime.validate_checkpoint_origin(manifest["model_root"], manifest["origin_lock"]["path"], require_weights=False)
    source = {"manifest_sha256": expected_sha, "input_sha256": {k: manifest[k]["sha256"] for k in INPUTS},
              "code_sha256": manifest["code_sha256"], "model_id": runtime.MODEL_ID,
              "model_revision": runtime.REVISION}
    return manifest, entries, meta, source


def update_plan(entries):
    """Two epochs, exact-once teachers; batch9 with two nonempty tail5 groups."""
    require(len(entries) == RECORDS and len({e["id"] for e in entries}) == RECORDS,
            "exact_unique1099_entries_required")
    result = []
    for epoch in range(2):
        rng = random.Random(137 + epoch)
        positions = list(range(RECORDS))
        rng.shuffle(positions)
        ordered = []
        for start in range(0, RECORDS, 96):
            ordered.extend(sorted(positions[start:start + 96], key=lambda i: entries[i]["tokens"]))
        groups = [ordered[start:start + 9] for start in range(0, RECORDS, 9)]
        require(len(groups[-1]) == 1 and len(groups[-2]) == 9, "expected1099_batch9_tail1")
        tail = groups[-2] + groups[-1]
        groups[-2:] = [tail[:5], tail[5:]]
        rng.shuffle(groups)
        for group in groups:
            result.append({"epoch": epoch + 1, "update": len(result) + 1,
                           "record_ids": [entries[i]["id"] for i in group]})
    require(len(result) == 246 and sum(len(g["record_ids"]) for g in result) == 2198,
            "fixed_training_budget_changed")
    return result


def partition(group, rank):
    require(type(rank) is int and 0 <= rank < 3, "three_rank_partition_required")
    ids = group["record_ids"]
    require(len(ids) in (5, 9) and len(set(ids)) == len(ids), "unique_nonempty_tail_required")
    return ids[rank::3]


def loss_scale(global_supervised_tokens):
    require(type(global_supervised_tokens) is int and global_supervised_tokens > 0, "positive_global_supervised_tokens_required")
    return 3.0 / global_supervised_tokens


def unpack(record):
    import torch
    require(isinstance(record, dict) and isinstance(record.get("inputs"), dict) and "labels" in record,
            "native_encoded_wrapper_required")
    inputs, labels = record["inputs"], record["labels"]
    keys = set(inputs)
    require({"input_ids", "attention_mask"} <= keys <= SEQUENCE_KEYS | IMAGE_KEYS, "unknown_or_missing_processor_keys")
    require(not keys & IMAGE_KEYS or IMAGE_KEYS <= keys, "image_pixels_and_grid_must_occur_together")
    ids = inputs["input_ids"]
    require(isinstance(ids, torch.Tensor) and ids.ndim == 2 and ids.shape[0] == 1
            and ids.shape[1] > 0 and ids.dtype == torch.long, "native_batch1_long_ids_required")
    require(isinstance(labels, torch.Tensor) and labels.shape == ids.shape and labels.dtype == ids.dtype
            and labels.device == ids.device and bool(((labels == -100) | (labels == ids)).all()),
            "native_labels_must_match_source_tokens")
    require(all(isinstance(inputs[k], torch.Tensor) and inputs[k].shape == ids.shape
                and inputs[k].dtype == ids.dtype and inputs[k].device == ids.device for k in keys & SEQUENCE_KEYS),
            "sequence_metadata_shape_type_device_mismatch")
    attention = inputs["attention_mask"]
    require(bool(((attention == 0) | (attention == 1)).all())
            and bool((labels[attention == 0] == -100).all()), "attention_or_padding_targets_invalid")
    if IMAGE_KEYS <= keys:
        pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
        require(isinstance(pixels, torch.Tensor) and pixels.ndim == 2 and pixels.is_floating_point()
                and pixels.shape[0] > 0 and bool(torch.isfinite(pixels).all()), "finite_native_pixel_matrix_required")
        require(isinstance(grid, torch.Tensor) and grid.ndim == 2 and grid.shape[1] == 3 and grid.shape[0] > 0
                and grid.dtype == torch.long and bool((grid > 0).all())
                and int(grid.prod(1).sum()) == pixels.shape[0], "image_grid_patch_mismatch")
        require(record.get("image_grid_thw", grid.tolist()) == grid.tolist(), "wrapper_grid_metadata_mismatch")
    else:
        require(record.get("image_grid_thw", []) == [], "text_only_record_cannot_have_image_metadata")
    return inputs, labels


def collate_records(records, *, pad_token_id, padding_side="right"):
    import torch
    require(isinstance(records, (list, tuple)) and 1 <= len(records) <= 3, "one_to_three_native_records_required")
    require(type(pad_token_id) is int and pad_token_id >= 0 and padding_side in {"left", "right"},
            "explicit_tokenizer_padding_required")
    unpacked = [unpack(r) for r in records]
    sequence = set(unpacked[0][0]) & SEQUENCE_KEYS
    require(all(set(i) & SEQUENCE_KEYS == sequence for i, _ in unpacked), "sequence_key_sets_differ_no_fabrication")
    length = max(i["input_ids"].shape[1] for i, _ in unpacked)
    batch = {}
    for key in sorted(sequence):
        values = [i[key] for i, _ in unpacked]
        require(all(v.device == values[0].device and v.dtype == values[0].dtype for v in values),
                "batch_tensor_device_or_dtype_mismatch")
        result = values[0].new_full((len(records), length), pad_token_id if key == "input_ids" else 0)
        for at, value in enumerate(values):
            start = 0 if padding_side == "right" else length - value.shape[1]
            result[at, start:start + value.shape[1]] = value[0]
        batch[key] = result
    labels = unpacked[0][1].new_full((len(records), length), -100)
    for at, (_, value) in enumerate(unpacked):
        start = 0 if padding_side == "right" else length - value.shape[1]
        labels[at, start:start + value.shape[1]] = value[0]
    batch["labels"] = labels
    visual = [i for i, _ in unpacked if IMAGE_KEYS <= set(i)]
    if visual:
        for key in sorted(IMAGE_KEYS):
            values = [i[key] for i in visual]
            require(all(v.device == values[0].device and v.dtype == values[0].dtype
                        and v.shape[1:] == values[0].shape[1:] for v in values), "visual_batch_shape_dtype_device_mismatch")
            batch[key] = torch.cat(values, 0)
    require(int((labels[:, 1:] != -100).sum()) == sum(int((r["labels"][:, 1:] != -100).sum()) for r in records),
            "collation_changed_causal_target_count")
    return batch


def load_encoded(entry):
    import torch
    require(sha(entry["encoded_path"]) == entry["sha256"], "encoded_file_SHA_changed:" + entry["id"])
    row = torch.load(entry["encoded_path"], map_location="cpu", weights_only=True)
    inputs, labels = unpack(row)
    ids = inputs["input_ids"]
    require(row["id"] == entry["id"] and row["tokens"] == entry["tokens"] == ids.shape[1]
            and row["target_tokens"] == entry["target_tokens"] == int((labels[:, 1:] != -100).sum())
            and labels[0, 0].item() == -100 and digest(ids[0].tolist()) == entry["input_ids_sha256"]
            and digest(labels[0].tolist()) == entry["labels_sha256"], "encoded_tensor_index_identity_mismatch")
    require(row.get("model_id") == runtime.MODEL_ID and row.get("model_revision") == runtime.REVISION
            and row.get("enable_thinking") is False and row.get("weight", 1.0) == 1.0,
            "native_model_or_supervision_metadata_changed")
    return row


def adapter_digest(parameters):
    import torch
    value = hashlib.sha256()
    for name, parameter in parameters:
        value.update(json.dumps([name, list(parameter.shape), str(parameter.dtype)], separators=(",", ":")).encode())
        value.update(parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


def wait_file(path, launch, failures, seconds=600):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        require(not any(p.exists() for p in failures), "peer_training_failure_no_retry")
        if Path(path).is_file():
            try:
                data = read(path)
            except json.JSONDecodeError:
                time.sleep(.05); continue
            require(data.get("launch_id") == launch, "stale_or_different_launch_receipt")
            return data
        time.sleep(.05)
    raise TimeoutError("bounded_peer_wait:" + str(path))


def environment():
    require(os.environ.get("WORLD_SIZE") == os.environ.get("LOCAL_WORLD_SIZE") == "3"
            and os.environ.get("RANK") in {"0", "1", "2"}
            and os.environ.get("LOCAL_RANK") == os.environ.get("RANK")
            and os.environ.get("TORCHELASTIC_RESTART_COUNT") == "0", "exact_three_local_ranks_no_restarts")
    launch = os.environ.get("TORCHELASTIC_RUN_ID", "")
    require(launch and launch != "none", "unique_torchrun_launch_required")
    return int(os.environ["RANK"]), launch


def checkpoint_path(output, update):
    return Path(output) / ("final_epoch2_adapter" if update == 246 else f"checkpoint_update{update:04d}")


def train(manifest_path, manifest_sha, output):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    rank, launch = environment()
    output, rank_out = Path(output).absolute(), Path(output).absolute() / f"RANK_{rank}"
    owned, initialized = False, False
    started = time.monotonic()
    failures = [output / f"RANK_{r}/FAILURE.json" for r in range(3)]
    failures.append(output / "FAILURE.json")
    try:
        if rank == 0:
            output.mkdir(parents=True, exist_ok=False)
            write(output / "CLAIM.json", {"version": VERSION, "launch_id": launch, "pid": os.getpid(),
                  "manifest_sha256": manifest_sha, "automatic_retry": False, "started_at_utc": now()})
        else:
            wait_file(output / "CLAIM.json", launch, failures)
        rank_out.mkdir(exist_ok=False); owned = True
        write(rank_out / "CLAIM.json", {"launch_id": launch, "rank": rank, "pid": os.getpid(),
                                      "automatic_retry": False, "started_at_utc": now()})
        torch.set_num_threads(4)
        manifest, entries, meta, source = metadata(manifest_path, manifest_sha)
        # Disjoint CPU validation covers every cached tensor once globally.
        for index, entry in enumerate(entries):
            if index % 3 == rank:
                load_encoded(entry)
        write(rank_out / "READY.json", {"launch_id": launch, "rank": rank, "pid": os.getpid(), "source": source})
        if rank == 0:
            peers = [wait_file(output / f"RANK_{r}/READY.json", launch, failures) for r in range(3)]
            require(all(p["source"] == source for p in peers), "rank_source_locks_differ")
            require(torch.cuda.is_available() and torch.cuda.device_count() == 3
                    and all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(3)), "three_BF16_GPUs_required")
            query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, check=True, timeout=20)
            actual = {int(s.strip()) for s in query.stdout.splitlines() if s.strip()}
            require(actual <= {p["pid"] for p in peers}, "unrelated_GPU_worker_present")
            write(output / "GPU_GATE.json", {"launch_id": launch, "status": "passed", "source": source,
                  "rank_pids": [p["pid"] for p in peers], "compute_pids": sorted(actual)})
        else:
            require(wait_file(output / "GPU_GATE.json", launch, failures)["source"] == source, "GPU_gate_source_changed")
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", timeout=timedelta(seconds=300)); initialized = True
        require(dist.get_world_size() == 3 and dist.get_rank() == rank, "actual_process_group_changed")
        import transformers
        require(torch.__version__ == "2.8.0+cu128" and transformers.__version__ == "5.14.1", "pinned_runtime_required")
        random.seed(137); torch.manual_seed(137); torch.cuda.manual_seed_all(137)
        model = runtime.load_generic_b(manifest["model_root"], manifest["origin_lock"]["path"],
                                      dtype=torch.bfloat16, attn_implementation="sdpa").to(rank)
        parameters, targets = runtime.inject_fresh_language_lora(model, 16, 32)
        assert_lora_only(model, parameters)
        require(sum(p.numel() for _, p in parameters) == 32464896
                and not any(torch.count_nonzero(p).item() for n, p in parameters if n.endswith("lora_B")),
                "exact_fresh_language_LoRA_required")

        def agree(value):
            found = [None] * 3
            dist.all_gather_object(found, value)
            require(all(v == value for v in found), "rank_adapter_digest_mismatch")
            return value

        initial_hash = agree(adapter_digest(parameters))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        wrapper = DDP(make_loss_wrapper(model, 64), device_ids=[rank], output_device=rank,
                      broadcast_buffers=False, find_unused_parameters=False)
        wrapper.train()
        require(model.training and model.is_gradient_checkpointing, "actual_training_checkpointing_mode_required")
        require(agree(adapter_digest(parameters)) == initial_hash, "DDP_broadcast_changed_fresh_adapter")
        frozen_before = frozen_parameter_samples(model)
        initial_B = {n: p.detach().clone() for n, p in parameters if n.endswith("lora_B")}
        optimizer = torch.optim.AdamW([p for _, p in parameters], lr=1e-4,
            betas=(.9, .999), eps=1e-8, weight_decay=0.0)
        require(not optimizer.state, "optimizer_must_start_fresh")
        write(rank_out / "RUNTIME.json", {"launch_id": launch, "rank": rank, "config": CONFIG,
            "torch": torch.__version__, "transformers": transformers.__version__, "target_modules": targets,
            "trainable_parameters": sum(p.numel() for _, p in parameters),
            "fresh_adapter": True, "old_adapter_loaded": False, "frozen_before": frozen_before,
            "initial_adapter_digest": initial_hash})
        plan = update_plan(entries)
        write(rank_out / "UPDATE_PLAN.json", plan)
        indexed = {e["id"]: e for e in entries}
        updates = presentations = 0
        torch.cuda.reset_peak_memory_stats(rank)
        with (rank_out / "steps.jsonl").open("x") as log, (rank_out / "COST.jsonl").open("x") as costs:
            for group in plan:
                step_started = time.monotonic()
                ids = partition(group, rank)
                encoded = [load_encoded(indexed[key]) for key in ids]
                batch = collate_records(encoded, pad_token_id=meta["pad_token_id"], padding_side=meta["padding_side"])
                labels = batch.pop("labels")
                local_tokens = int((labels[:, 1:] != -100).sum())
                counts = torch.tensor([local_tokens, len(ids), 1], dtype=torch.int64, device=rank)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                global_tokens = sum(indexed[key]["target_tokens"] for key in group["record_ids"])
                require(counts.cpu().tolist() == [global_tokens, len(group["record_ids"]), 3],
                        "global_token_or_presentation_budget_mismatch")
                write(rank_out / f"UPDATE{group['update']:04d}_CLAIM.json",
                      {"launch_id": launch, **group, "rank": rank, "local_record_ids": ids,
                       "local_tokens": local_tokens, "global_tokens": global_tokens, "loss_scale": loss_scale(global_tokens)})
                optimizer.zero_grad(set_to_none=True)
                log_row(costs, {"event": "outer_training_forward_attempt", "update": group["update"],
                               "record_ids": ids, "rank": rank, "attempt": 1})
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    token_sum = wrapper(move_to_device(batch, rank), labels.to(rank))
                    loss = token_sum * loss_scale(global_tokens)
                require(torch.isfinite(token_sum).item() and torch.isfinite(loss).item(), "nonfinite_loss_no_retry")
                loss.backward()
                require(all(p.grad is not None for _, p in parameters), "missing_language_LoRA_gradient")
                norm = torch.nn.utils.clip_grad_norm_([p for _, p in parameters], 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1; presentations += len(ids)
                total_ce = token_sum.detach().double()
                dist.all_reduce(total_ce, op=dist.ReduceOp.SUM)
                check = updates == 1 or updates % 50 == 0 or updates in (123, 246)
                adapter_hash = agree(adapter_digest(parameters)) if check else None
                require(not check or all(torch.isfinite(p).all().item() for _, p in parameters), "nonfinite_adapter")
                event = {"launch_id": launch, **group, "rank": rank, "local_record_ids": ids,
                         "local_supervised_tokens": local_tokens, "global_supervised_tokens": global_tokens,
                         "local_cross_entropy_sum": float(token_sum.detach()),
                         "global_token_mean_loss": float(total_ce / global_tokens), "grad_norm": float(norm),
                         "learning_rate": 1e-4, "adapter_state_sha256_across_ranks": adapter_hash,
                         "step_seconds": time.monotonic() - step_started,
                         "elapsed_seconds": time.monotonic() - started}
                log_row(log, event)
                log_row(costs, {"event": "optimizer_update_completed", "update": updates,
                               "rank": rank, "record_presentations": presentations})
                print(json.dumps(event, ensure_ascii=False), flush=True)
                if updates == 1:
                    require(frozen_parameter_samples(model) == frozen_before, "base_changed_at_first_update")
                    write(rank_out / "FIRST_UPDATE_GATE.json", {"launch_id": launch, "rank": rank,
                        "status": "passed", "update": 1, "adapter_sha256": adapter_hash,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(rank),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(rank),
                        "no_extra_preflight_forward": True})
                    dist.barrier()
                    if rank == 0:
                        gates = [read(output / f"RANK_{r}/FIRST_UPDATE_GATE.json") for r in range(3)]
                        require(all(g["adapter_sha256"] == adapter_hash and g["launch_id"] == launch for g in gates),
                                "first_update_rank_gate_mismatch")
                        write(output / "FIRST_UPDATE_GATE.json", {"launch_id": launch, "status": "passed",
                            "all_three_ranks_passed": True, "global_optimizer_updates": 1,
                            "outer_training_forwards": 3, "no_extra_smoke_forward": True, "gates": gates})
                    dist.barrier()
                if updates % 50 == 0 or updates in (123, 246):
                    folder = checkpoint_path(output, updates)
                    dist.barrier()
                    if rank == 0:
                        from safetensors.torch import save_file
                        folder.mkdir(exist_ok=False)
                        save_file({n: p.detach().cpu().contiguous() for n, p in parameters},
                                  str(folder / "language_lora.safetensors"))
                        torch.save(optimizer.state_dict(), folder / "optimizer.pt")
                        write(folder / "adapter_config.json", {"format": "qwen35_language_lora",
                            "model_id": runtime.MODEL_ID, "model_revision": runtime.REVISION, "rank": 16,
                            "alpha": 32, "target_modules": targets, "training": CONFIG,
                            "selection": "fixed_final_epoch2_only", "epoch": group["epoch"], "update": updates,
                            "adapter_sha256": sha(folder / "language_lora.safetensors")})
                        write(folder / "TRAIN_STATE.json", {"launch_id": launch, "source": source, "update": updates,
                            "epoch": group["epoch"], "next_update": updates + 1, "world_size": 3,
                            "adapter_state_digest": adapter_hash, "recovery_artifact_only_not_model_selection": updates != 246})
                    dist.barrier()
                    torch.save({"python_random": random.getstate(), "torch_cpu": torch.get_rng_state(),
                                "torch_cuda": torch.cuda.get_rng_state(rank)}, folder / f"rng_rank{rank}.pt")
                    disk = agree(sha(folder / "language_lora.safetensors"))
                    dist.barrier()
                    if rank == 0:
                        write(folder / "COMPLETION.json", {"launch_id": launch, "update": updates,
                            "status": "three_rank_checkpoint_committed", "adapter_sha256": disk,
                            "optimizer_sha256": sha(folder / "optimizer.pt"),
                            "rng_sha256": [sha(folder / f"rng_rank{r}.pt") for r in range(3)],
                            "selected_as_final": updates == 246})
                    dist.barrier()
        require(updates == 246 and presentations == sum(len(partition(g, rank)) for g in plan),
                "training_budget_not_complete")
        assert_lora_only(model, parameters)
        require(frozen_parameter_samples(model) == frozen_before, "frozen_parameters_changed")
        changed = sum(float((p.detach() - initial_B[n]).float().norm()) for n, p in parameters if n.endswith("lora_B"))
        require(math.isfinite(changed) and changed > 0, "LoRA_not_updated")
        require(metadata(manifest_path, manifest_sha)[3] == source, "training_source_changed")
        for index, entry in enumerate(entries):
            if index % 3 == rank:
                require(sha(entry["encoded_path"]) == entry["sha256"], "post_training_encoded_SHA_changed")
        final_hash = agree(adapter_digest(parameters))
        write(rank_out / "COMPLETION.json", {"launch_id": launch, "rank": rank,
            "status": "rank_verified_before_global_commit", "optimizer_updates": updates,
            "record_presentations": presentations, "outer_training_forward_calls": updates,
            "adapter_state_digest": final_hash, "source": source, "LoRA_B_change_norm_sum": changed,
            "frozen_before": frozen_before, "frozen_after": frozen_parameter_samples(model),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(rank),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(rank)})
        dist.barrier()
        if rank == 0:
            peers = [read(output / f"RANK_{r}/COMPLETION.json") for r in range(3)]
            require(all(p["launch_id"] == launch and p["adapter_state_digest"] == final_hash and p["source"] == source
                        and p["optimizer_updates"] == 246 for p in peers), "peer_final_verification_failed")
            require(sum(p["record_presentations"] for p in peers) == 2198, "global_presentation_count_changed")
            adapter = checkpoint_path(output, 246) / "language_lora.safetensors"
            write(output / "COMPLETION.json", {"version": VERSION, "status": "full1099_two_epoch_three_GPU_SFT_completed_NOT_accuracy",
                "launch_id": launch, "source": source, "training": CONFIG, "records": 1099,
                "optimizer_updates": 246, "record_presentations": 2198, "outer_training_forward_calls": 738,
                "rank_record_presentations": [p["record_presentations"] for p in peers],
                "adapter_path": str(adapter), "adapter_sha256": sha(adapter),
                "adapter_state_sha256_across_ranks": final_hash, "selection": "fixed_final_epoch2_only",
                "fresh_adapter": True, "old_adapter_loaded": False, "processor_calls": 0,
                "generation_calls": 0, "evaluation_forwards": 0, "new_specialist_or_A_forwards": 0,
                "TEST_access": False, "automatic_retry": False, "semantic_accuracy_certified": False,
                "elapsed_seconds": time.monotonic() - started, "finished_at_utc": now()})
        dist.barrier()
    except BaseException:
        failure = {"version": VERSION, "launch_id": launch, "rank": rank, "traceback": traceback.format_exc(),
                   "partial_outputs_preserved": True, "automatic_retry": False, "finished_at_utc": now()}
        if owned and not (rank_out / "FAILURE.json").exists():
            write(rank_out / "FAILURE.json", failure)
        raise
    finally:
        if initialized:
            dist.destroy_process_group()


def digest_value(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def make_loss_wrapper(backbone, chunk_tokens=64):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint

    class TokenSumLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone

        def forward(self, inputs, labels):
            hidden = self.backbone.model(**inputs, use_cache=False).last_hidden_state
            batch_ids, positions = (labels[:, 1:] != -100).nonzero(as_tuple=True)
            if not len(positions):
                raise ValueError("Rank has no causal assistant targets")
            states, targets = hidden[batch_ids, positions], labels[batch_ids, positions + 1]
            terms = []
            for start in range(0, len(targets), chunk_tokens):
                stop = start + chunk_tokens
                def part(x, y):
                    return F.cross_entropy(self.backbone.lm_head(x).float(), y, reduction="sum")
                terms.append(checkpoint(part, states[start:stop], targets[start:stop], use_reentrant=False))
            return torch.stack(terms).sum()

    if type(chunk_tokens) is not int or chunk_tokens < 1:
        raise ValueError("Positive vocabulary-loss chunk required")
    return TokenSumLoss()


def move_to_device(value, device):
    """Keep tensor/non-tensor processor metadata, including nested containers."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def assert_lora_only(model, named_parameters):
    expected = {name for name, parameter in named_parameters}
    actual = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not actual or actual != expected or any(
            "language_model" not in name.split(".") or ".lora_" not in name for name in actual):
        raise ValueError("Only fresh language LoRA may enter the optimizer")
    if any(str(parameter.dtype) != "torch.float32" for _, parameter in named_parameters):
        raise ValueError("Trainable LoRA tensors must remain float32")


def frozen_parameter_samples(model):
    """Small deterministic samples across EVERY frozen tensor, not a full hash."""
    values = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            continue
        flat = parameter.detach().flatten()
        positions = sorted({0, max(0, flat.numel() // 2), max(0, flat.numel() - 1)}) if flat.numel() else []
        values[name] = {"shape": list(parameter.shape), "dtype": str(parameter.dtype),
                        "samples": flat[positions].float().cpu().tolist() if positions else []}
    return {"coverage": "first/middle/last element of each frozen tensor; NOT full parameter hash",
            "tensor_count": len(values), "sha256": digest_value(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "train"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.action == "verify":
        manifest, entries, meta, source = metadata(args.manifest, args.manifest_sha)
        print(json.dumps({"status": "metadata_verified_no_GPU_or_processor", "records": len(entries),
                          "source": source, "padding": [meta["pad_token_id"], meta["padding_side"]]}))
    else:
        require(args.output, "fresh_training_output_required")
        train(args.manifest, args.manifest_sha, args.output)


if __name__ == "__main__":
    main()



