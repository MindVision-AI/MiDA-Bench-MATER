"""Load the local Qwen3.5 model and encode requests for batch generation."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from mida.agent import qwen_model as runtime
from mida.paths import sha

MAX_NEW_TOKENS, MAX_CONTEXT_TOKENS = 1024, 16384
MIN_PIXELS, MAX_PIXELS = 16384, 262144
SEED = 20261017
TOOL_BOUNDARY = "</tool_call>"
PROCESSOR_FILES = frozenset({*runtime.METADATA_FILES, "tokenizer.json", "vocab.json",
    "merges.txt", "video_preprocessor_config.json"})


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _new_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _new_text(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def _prepare_transport(request, registry, asset_root=None):
    """Resolve images for initial and continued requests."""
    if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
        raise ValueError("A request with an explicit messages list is required")
    if not request["messages"] or request["messages"][-1].get("role") == "assistant":
        raise ValueError("Generation must follow a user or actual tool observation")
    # Check each image's episode, phase, checksum, and order before
    # replacing opaque refs with local paths in a deep transport-only copy.
    messages, images, refs = runtime.resolve_messages(request, registry, asset_root)
    for message in messages:
        if any(marker in json.dumps(message, ensure_ascii=False) for marker in
               ("<|im_start|>", "<|im_end|>", "<think>", "</think>")):
            raise ValueError("Reserved chat/reasoning delimiter in request")
        if message.get("reasoning_content") not in (None, ""):
            raise ValueError("Nonempty hidden reasoning is not a B input")
        message.pop("supervise", None)
        message.pop("loss_mask", None)
        calls = message.get("tool_calls")
        if not calls:
            continue
        if message.get("role") != "assistant" or not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("One structured assistant tool call per turn is required")
        function = calls[0].get("function", calls[0])
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            arguments = json.loads(arguments, object_pairs_hook=runtime._object_pairs,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite tool argument")))
        if not isinstance(arguments, dict):
            raise ValueError("Official Qwen3.5 template requires object tool arguments")
        json.dumps(arguments, allow_nan=False)
        function["arguments"] = arguments
    return messages, images, refs


def encode_request(request, registry, processor, asset_root=None):
    """CPU-only processed prompt; never truncates and accepts initial-only turns.

    The total context reserve includes all 1024 possible new tokens.  Returned
    details deliberately retain the exact rendered prompt and input IDs, not
    merely source-message counts or an approximation of image patch lengths.
    """
    original_digest = _digest(request)
    messages, images, refs = _prepare_transport(request, registry, asset_root)
    rendered = processor.apply_chat_template(messages, tools=copy.deepcopy(request.get("tools", [])),
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("Official processor returned an empty/nontext prompt")
    batch = processor(text=[rendered], images=images or None, padding=False,
        truncation=False, return_tensors="pt")
    ids = batch["input_ids"][0].tolist()
    if not ids or len(ids) + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS:
        raise ValueError("Processed context budget exceeded; no truncation or model attempt")
    if _digest(request) != original_digest:
        raise ValueError("Request changed while preparing transport")
    details = {"request_sha256": original_digest,
        "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "rendered_text": rendered, "input_ids": ids, "token_ids_sha256": _digest(ids),
        "input_tokens": len(ids), "image_bindings": refs,
        "image_grid_thw": batch["image_grid_thw"].tolist() if "image_grid_thw" in batch else [],
        "enable_thinking": False, "no_truncation": True,
        "max_context_tokens_including_generation": MAX_CONTEXT_TOKENS,
        "generation_tokens_reserved": MAX_NEW_TOKENS}
    return dict(batch), details


class LocalGenerator:
    """Local model, processor, and decoding state for the batch generator."""

    def __init__(self, model_root, origin_lock, asset_registry, asset_root=None, device="cuda:0"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from transformers import AutoProcessor, GenerationConfig
        from mida.agent.greedy_generation import checked_greedy_kwargs, EXPLICIT

        self.torch, self.device = torch, device
        self.registry, self.asset_root = copy.deepcopy(asset_registry), asset_root
        self.model_root = Path(model_root)
        self.origin_lock_sha256 = sha(origin_lock) if isinstance(origin_lock, (str, Path)) else _digest(origin_lock)
        torch.manual_seed(SEED)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(4)
        # Full origin, metadata, index and all shard hashes are validated once by
        # this loader.  It cannot load an old A/B adapter or substitute Qwen3-VL.
        self.model = runtime.load_generic_b(model_root, origin_lock,
            dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
        self.model.eval()
        if any("lora_" in name.lower() for name, _ in self.model.named_parameters()):
            raise ValueError("The executor backbone must be adapter-free before loading the MATER adapter")
        lock = self.model._validated_executor_origin
        hashes = lock.get("metadata_sha256", {})
        if not PROCESSOR_FILES <= hashes.keys():
            raise ValueError("Complete pinned tokenizer/processor hash lock is required")
        self.processor_sha256 = {name: sha(self.model_root / name) for name in sorted(PROCESSOR_FILES)}
        if any(self.processor_sha256[name] != hashes[name] for name in self.processor_sha256):
            raise ValueError("Pinned tokenizer/processor bytes changed")
        self.processor = AutoProcessor.from_pretrained(str(model_root), local_files_only=True,
            trust_remote_code=False, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        native = self.model.generation_config
        fallback_eos = copy.deepcopy(native.eos_token_id)
        fallback_ids = [fallback_eos] if type(fallback_eos) is int else fallback_eos
        if not isinstance(fallback_ids, list) or not fallback_ids or any(type(i) is not int or i < 0 for i in fallback_ids):
            raise ValueError("Model-config fallback EOS token contract is missing/invalid")
        # The complete official generation_config was not acquired. Transformers
        # therefore exposes model-config fallback EOS, which need not be the
        # pinned chat tokenizer's end-of-turn token. Keep those fallback IDs and
        # additionally stop on the hash-locked tokenizer/template chat EOS.
        tokenizer = self.processor.tokenizer
        chat_eos_text, chat_eos_id = tokenizer.eos_token, tokenizer.eos_token_id
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if (chat_eos_text != "<|im_end|>" or type(chat_eos_id) is not int or chat_eos_id <= 0
                or im_end != chat_eos_id
                or tokenizer.decode([chat_eos_id], skip_special_tokens=False) != "<|im_end|>"):
            raise ValueError("Pinned tokenizer chat EOS must consistently identify <|im_end|>")
        eos = list(dict.fromkeys([*fallback_ids, chat_eos_id]))
        self.eos_ids = frozenset(eos)
        eos_contract = {
            "model_generation_config_source": "model_config_fallback_not_complete_official_generation_config",
            "model_config_fallback_eos_token_ids": fallback_ids,
            "pinned_tokenizer_eos_token": chat_eos_text,
            "pinned_tokenizer_eos_token_id": chat_eos_id,
            "pinned_chat_template_sha256": self.processor_sha256["chat_template.jinja"],
            "effective_eos_token_ids": eos,
            "repair": "union_model_config_fallback_and_pinned_tokenizer_chat_eos",
        }
        # Do not inherit sampling/min-length/forced-output defaults.  Preserve
        # only native BOS/PAD/EOS transport IDs and explicitly freeze decoding.
        requested = GenerationConfig(bos_token_id=native.bos_token_id,
            pad_token_id=native.pad_token_id, eos_token_id=eos, **EXPLICIT)
        self.safe_kwargs, greedy_audit = checked_greedy_kwargs(self.model, requested)
        self._checked_greedy_kwargs, self._requested_config = checked_greedy_kwargs, requested
        self.contract = {"model_id": runtime.MODEL_ID,
            "model_revision": runtime.REVISION, "role": runtime.ROLE, "adapter": None,
            "seed": SEED, "enable_thinking": False,
            "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "max_new_tokens": MAX_NEW_TOKENS, "tool_call_boundary_stop": TOOL_BOUNDARY,
            "native_eos_token_ids": sorted(self.eos_ids), "eos_contract": eos_contract,
            "effective_generation_config": self.safe_kwargs["generation_config"].to_dict(),
            "effective_greedy_audit": greedy_audit,
            "origin_lock_sha256": self.origin_lock_sha256,
            "processor_sha256": self.processor_sha256,
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "deterministic_algorithms": "enabled_warn_only_best_effort",
            "automatic_retry": False}

    def _synchronize(self):
        if str(self.device).startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
