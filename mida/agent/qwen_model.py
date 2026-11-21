"""Prepare the Qwen3.5 executor backbone, adapters, and supervised token spans."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from mida.paths import sha

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ROLE = "B_generic"
EMPTY_THINK_PREFIX = "<think>\n\n</think>\n\n"
METADATA_FILES = ("config.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json")
LORA_TARGETS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                          "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                          "in_proj_qkvz", "in_proj_ba"})


def _read_lock(lock):
    return json.loads(Path(lock).read_text()) if isinstance(lock, (str, Path)) else copy.deepcopy(lock)


def validate_checkpoint_origin(model_root, origin_lock, *, require_weights=False):
    """Refuse A/old B adapters; bind official origin to local metadata/weights.

    Metadata-only validation is useful before an authorized weight acquisition;
    ``load_generic_b`` always requires a complete per-shard weight hash lock.
    A model_type alone is insufficient: Intern-Decision also uses qwen3_5.
    """
    root, lock = Path(model_root), _read_lock(origin_lock)
    if not isinstance(lock, dict) or any(lock.get(k) != v for k, v in
            (("model_id", MODEL_ID), ("revision", REVISION), ("role", ROLE))):
        raise ValueError("B origin must be the pinned official generic Qwen3.5-4B, not A/old B")
    if "decision" in str(root.resolve()).lower():
        raise ValueError("Intern-Decision/A checkpoint path is forbidden for B")
    if any((root / name).exists() for name in ("adapter_config.json", "adapter_model.safetensors", "language_lora.safetensors")):
        raise ValueError("Adapter directory is not a fresh generic B checkpoint")
    hashes = lock.get("metadata_sha256")
    if not isinstance(hashes, dict) or not set(METADATA_FILES).issubset(hashes):
        raise ValueError("Origin lock requires all processor/config metadata hashes")
    texts = {}
    for name in METADATA_FILES:
        path = root / name
        if not path.is_file() or sha(path) != hashes[name]:
            raise ValueError("Metadata hash mismatch: " + name)
        texts[name] = path.read_text()
    if any(marker in text.lower() for text in texts.values()
           for marker in ("intern-decision", "intern_decision", "<decision>", "decision_token")):
        raise ValueError("Decision-specialized tokenizer/checkpoint is forbidden for B")
    config = json.loads(texts["config.json"])
    if config.get("model_type") != "qwen3_5" or config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("Pinned generic B architecture mismatch")
    for key in ("model_id", "_name_or_path"):
        if key in config and config[key] != MODEL_ID:
            raise ValueError("Config origin differs from pinned generic B")
    if require_weights:
        weight_hashes = lock.get("weights_sha256")
        actual = {path.name for path in root.glob("*.safetensors")}
        if not isinstance(weight_hashes, dict) or not weight_hashes or set(weight_hashes) != actual:
            raise ValueError("Complete exact local safetensor weight hash lock is required")
        for name, digest in weight_hashes.items():
            if Path(name).name != name or not name.endswith(".safetensors") or sha(root / name) != digest:
                raise ValueError("Weight hash mismatch/unsafe shard name: " + name)
        index = root / "model.safetensors.index.json"
        if index.exists():
            if sha(index) != hashes.get(index.name):
                raise ValueError("Safetensor index must have a locked metadata hash")
            weight_map = json.loads(index.read_text()).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map or set(weight_map.values()) != actual:
                raise ValueError("Safetensor index refers to unbound/incomplete shards")
        elif len(actual) != 1:
            raise ValueError("Multiple safetensor shards require a locked index")
        if list(root.glob("*.bin")):
            raise ValueError("Unexpected alternate binary checkpoint")
    return lock


def load_generic_b(model_root, origin_lock, **kwargs):
    """Only explicit caller invocation can load a fully cached model; no adapter.

    No downloader, fallback architecture, trust_remote_code or old LoRA loader
    is provided.  Unsupported transformers versions fail with an actionable
    error rather than silently selecting a Qwen3-VL/Decision class.
    """
    lock = validate_checkpoint_origin(model_root, origin_lock, require_weights=True)
    if any(key in kwargs for key in ("adapter", "adapter_path", "checkpoint", "revision", "trust_remote_code", "local_files_only",
                                    "config", "state_dict", "from_tf", "from_flax", "subfolder", "variant", "use_safetensors")):
        raise ValueError("Loading overrides/adapters are not permitted")
    try:
        from transformers import Qwen3_5ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("Cached runtime lacks Qwen3_5ForConditionalGeneration; do not substitute another model") from exc
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_root), local_files_only=True, trust_remote_code=False, use_safetensors=True, **kwargs)
    if getattr(model.config, "model_type", None) != "qwen3_5":
        raise ValueError("Loaded B model architecture mismatch")
    model._validated_executor_origin = lock
    return model


def _object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate tool argument key")
        result[key] = value
    return result


def prepare_transport_messages(record, registry, asset_root=None):
    """Resolve frozen image hashes, decode arguments on a transport-only copy."""
    _turn_flags(record.get("messages"))
    messages, images, refs = resolve_messages(record, registry, asset_root)
    for message in messages:
        if any(marker in json.dumps(message, ensure_ascii=False) for marker in
               ("<|im_start|>", "<|im_end|>", "<think>", "</think>")):
            raise ValueError("Reserved chat/reasoning delimiter in teacher source")
        if message.get("reasoning_content") not in (None, ""):
            raise ValueError("Nonempty reasoning content is not a B target")
        message.pop("supervise", None)
        message.pop("loss_mask", None)
        calls = message.get("tool_calls")
        if not calls:
            continue
        if message.get("role") != "assistant" or not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("B protocol requires a single assistant tool call")
        function = calls[0].get("function", calls[0])
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            arguments = json.loads(arguments, object_pairs_hook=_object_pairs,
                                   parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite tool argument")))
        if not isinstance(arguments, dict):
            raise ValueError("Official Qwen3.5 template requires object tool arguments")
        json.dumps(arguments, allow_nan=False)
        function["arguments"] = arguments
    return messages, images, refs


def _expected_control_prefixes(messages):
    actual_users = [i for i, m in enumerate(messages) if m.get("role") == "user"
                    and not (isinstance(m.get("content"), str) and m["content"].strip().startswith("<tool_response>")
                             and m["content"].strip().endswith("</tool_response>"))]
    if not actual_users:
        raise ValueError("Official template requires an actual user observation")
    return [i > actual_users[-1] for i, message in enumerate(messages) if message["role"] == "assistant"]


def encode_record_masked(record, registry, processor, max_tokens, asset_root=None):
    """Exact processed-token masks, no thinking targets and no truncation.

    Empty <think> control prefixes inserted by the official template are kept in
    context but never trained; answer/tool-call bodies and im_end alone train.
    This does not certify compatibility until a real processor preflight passes.
    """
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    flags = _turn_flags(record.get("messages"))
    messages, images, refs = prepare_transport_messages(record, registry, asset_root)
    text = processor.apply_chat_template(messages, tools=record.get("tools"), tokenize=False,
                                         add_generation_prompt=False, enable_thinking=False)
    batch = processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors="pt")
    ids = batch["input_ids"][0].tolist()
    if len(ids) > max_tokens:
        raise ValueError(f"Token budget exceeded, not truncated: {record['id']} {len(ids)}>{max_tokens}")
    tok = processor.tokenizer
    base, spans = assistant_token_mask(ids, tok.convert_tokens_to_ids("<|im_start|>"),
        tok.convert_tokens_to_ids("<|im_end|>"), tok.encode("assistant\n", add_special_tokens=False))
    mask = build_turn_supervision_mask(ids, base, spans, record["messages"])
    prefix = tok.encode(EMPTY_THINK_PREFIX, add_special_tokens=False)
    if not prefix:
        raise ValueError("Empty control-prefix tokenization")
    control_spans = []
    for expected, span in zip(_expected_control_prefixes(messages), spans):
        body = span["body"]
        if expected:
            if ids[body:body + len(prefix)] != prefix or body + len(prefix) >= span["end"]:
                raise ValueError("Actual processed empty-think control prefix mismatch/empty answer")
            for index in range(body, body + len(prefix)):
                mask[index] = False
            control_spans.append({"start": body, "end_exclusive": body + len(prefix)})
    attention = batch.get("attention_mask")
    if attention is not None:
        attention = attention[0].tolist()
        if len(attention) != len(ids) or any(value not in (0, 1) for value in attention):
            raise ValueError("Invalid attention mask")
        mask = [enabled and bool(attention[i]) for i, enabled in enumerate(mask)]
    image_ids = {tok.convert_tokens_to_ids(token) for token in
                 ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>", "<|video_pad|>")}
    if any(enabled and token in image_ids for enabled, token in zip(mask, ids)):
        raise ValueError("Image/video token must never be supervised")
    if not any(mask):
        raise ValueError("No answer/tool-call targets remain")
    labels = batch["input_ids"].clone()
    for i, enabled in enumerate(mask):
        if not enabled:
            labels[0, i] = -100
    return {"id": record["id"], "inputs": dict(batch), "labels": labels,
            "tokens": len(ids), "base_target_tokens": sum(base), "target_tokens": sum(mask),
            "assistant_spans": spans, "assistant_supervision": [
                {**span, "assistant_turn": i, "supervise": flag}
                for i, (span, flag) in enumerate(zip(spans, flags))],
            "masked_control_spans": control_spans, "image_bindings": refs,
            "image_grid_thw": batch["image_grid_thw"].tolist() if "image_grid_thw" in batch else [],
            "lane": record["lane"], "weight": record.get("sampling_weight", 1.0),
            "model_id": MODEL_ID, "model_revision": REVISION, "enable_thinking": False}


def inject_fresh_language_lora(model, rank=16, alpha=32):
    """Fresh LoRA for actual full/linear-attention language Linear projections.

    Vision, projector, LM head, base weights and convolutions remain frozen.
    """
    import torch
    from torch import nn
    from torch.nn import functional as functional
    origin = getattr(model, "_validated_executor_origin", {})
    if any(origin.get(k) != v for k, v in (("model_id", MODEL_ID), ("revision", REVISION), ("role", ROLE))):
        raise ValueError("Only a validated generic B may receive fresh language LoRA")
    if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid LoRA rank/alpha")
    if any("lora_" in name.lower() for name, _ in model.named_parameters()):
        raise ValueError("Existing A/old B/current LoRA cannot be reused")

    class LowRankLinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.in_features, self.out_features = base, base.in_features, base.out_features
            self.scale = alpha / rank
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        @property
        def weight(self):
            return self.base.weight

        def forward(self, x):
            update = functional.linear(functional.linear(x.float(), self.lora_A), self.lora_B) * self.scale
            return self.base(x) + update.to(x.dtype)

    names = [name for name, module in model.named_modules()
             if "language_model" in name.split(".") and isinstance(module, nn.Linear)
             and not {"visual", "vision", "projector", "mm_projector"}.intersection(name.split("."))
             and name.rsplit(".", 1)[-1] in LORA_TARGETS]
    if not names or not any("linear_attn" in name.split(".") for name in names) or not any("self_attn" in name.split(".") for name in names):
        raise ValueError("Actual hybrid language attention Linear targets are incomplete")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name in names:
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, LowRankLinear(model.get_submodule(name)))
    trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if not trainable or any("language_model" not in name.split(".") or ".lora_" not in name for name, _ in trainable):
        raise ValueError("Only fresh language LoRA may train")
    return trainable, names


def assistant_token_mask(ids, start_id, end_id, assistant_header):
    """Fail closed on unbalanced template delimiters; no string-offset guessing."""
    result = [False] * len(ids)
    roles = []
    pos = 0
    while pos < len(ids):
        if ids[pos] != start_id:
            pos += 1
            continue
        try:
            end = ids.index(end_id, pos + 1)
        except ValueError as exc:
            raise ValueError("Unclosed chat message (truncation forbidden)") from exc
        if start_id in ids[pos + 1:end]:
            raise ValueError("Nested chat delimiter in source content")
        body = pos + 1 + len(assistant_header)
        is_assistant = ids[pos + 1:body] == list(assistant_header)
        if is_assistant:
            if body >= end:
                raise ValueError("Empty assistant training target")
            result[body:end + 1] = [True] * (end + 1 - body)
            roles.append({"start": pos, "body": body, "end": end})
        pos = end + 1
    if not roles or not any(result):
        raise ValueError("No assistant targets")
    return result, roles


def resolve_messages(record, registry, asset_root=None):
    """Opaque refs are resolved for transport only, never inserted in text."""
    from PIL import Image
    messages = copy.deepcopy(record["messages"])
    images, refs = [], []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image":
                continue
            ref = part.get("image_ref")
            if ref not in registry:
                raise ValueError(f"Unbound image ref: {ref}")
            item = registry[ref]
            if item.get("episode_handle") != record.get("episode_handle") or item.get("phase") != part.get("phase"):
                raise ValueError("Image episode/phase binding changed")
            path = Path(item.get("staged_path", item.get("path", item.get("source_path", ""))))
            if asset_root is not None:
                path = Path(asset_root) / item.get("staged_name", path.name)
            if sha(path) != item["sha256"]:
                raise ValueError("Image bytes changed: " + ref)
            with Image.open(path) as image:
                if item.get("width") is not None and image.width != item["width"]:
                    raise ValueError("Image width metadata changed")
                if item.get("height") is not None and image.height != item["height"]:
                    raise ValueError("Image height metadata changed")
                images.append(image.convert("RGB"))
            refs.append({"image_ref": ref, "phase": part.get("phase"), "sha256": item["sha256"]})
            part.clear()
            part.update({"type": "image", "image": str(path)})
    if [(r["image_ref"], r["phase"]) for r in refs] != [(r["image_ref"], r["phase"]) for r in record.get("assets", [])]:
        raise ValueError("Image order differs from frozen record assets")
    return messages, images, refs


def _turn_flags(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    flags = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {index} must be an object")
        role = message.get("role")
        if role not in {"system", "user", "tool", "assistant"}:
            raise ValueError(f"Unsupported message role at {index}: {role!r}")
        present = "supervise" in message
        value = message.get("supervise")
        if role == "assistant" and not present:
            raise ValueError(f"Assistant turn {index} requires explicit supervise boolean")
        if present and type(value) is not bool:
            raise ValueError(f"supervise must be a boolean at message {index}")
        if role != "assistant" and present and value:
            raise ValueError(f"Non-assistant message {index} cannot be supervised")
        expected = bool(value) if role == "assistant" else False
        if "loss_mask" in message:
            loss_mask = message["loss_mask"]
            if type(loss_mask) is not int or loss_mask not in (0, 1):
                raise ValueError(f"loss_mask must be integer 0 or 1 at message {index}")
            if loss_mask != int(expected):
                raise ValueError(f"loss_mask disagrees with supervise/role at message {index}")
        if role == "assistant":
            flags.append(expected)
    if not flags or not any(flags):
        raise ValueError("No supervised assistant turn remains")
    return flags


def build_turn_supervision_mask(ids, base_assistant_mask, assistant_spans, messages):
    """Filter supervised assistant spans in original assistant-turn order.

    All inputs may be ordinary Python lists; no torch/tokenizer is required.
    ``assistant_spans`` is the frozen encoder's processed-token alignment,
    not offsets into a rendered string.  Returns one bool per input token.
    Malformed, overlapping, missing or partial spans fail closed.
    """
    flags = _turn_flags(messages)
    if len(ids) != len(base_assistant_mask):
        raise ValueError("Input IDs and base assistant mask lengths differ")
    if any(type(value) is not bool for value in base_assistant_mask):
        raise ValueError("Base assistant mask must contain booleans")
    if len(assistant_spans) != len(flags):
        raise ValueError("Actual assistant span count differs from source turns")
    union = [False] * len(ids)
    result = [False] * len(ids)
    previous_end = -1
    for enabled, span in zip(flags, assistant_spans):
        if not isinstance(span, dict):
            raise ValueError("Assistant span must be an object")
        positions = [span.get(key) for key in ("start", "body", "end")]
        if any(type(position) is not int for position in positions):
            raise ValueError("Assistant span positions must be integers")
        start, body, end = positions
        if not (previous_end < start < body <= end < len(ids)):
            raise ValueError("Assistant spans must be nonempty, ordered and disjoint")
        for position in range(body, end + 1):
            union[position] = True
            result[position] = enabled
        previous_end = end
    if union != list(base_assistant_mask):
        raise ValueError("Actual spans do not exactly cover the base assistant mask")
    if not any(result):
        raise ValueError("No supervised target token remains")
    return result
