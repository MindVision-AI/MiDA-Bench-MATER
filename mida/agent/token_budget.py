"""Reserve 2,048 generation tokens within the executor context window."""
from copy import deepcopy
from mida.agent.qwen_generation import MAX_CONTEXT_TOKENS, encode_request as encode_1024
from mida.agent.decode_settings import checked_greedy_kwargs

MAX_NEW_TOKENS = 2048
PATCH = {"baseline_output_tokens": 1024,
         "output_tokens": 2048, "total_context_tokens": 16384,
         "only_budget_changed": True, "single_generate_disabled": True}


def encode_request(request, registry, processor, asset_root=None):
    # Apply the batch generation reserve after encoding.
    batch, info = encode_1024(request, registry, processor, asset_root)
    if info["input_tokens"] + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS:
        raise ValueError("Processed context budget exceeded; no truncation or model attempt")
    info["generation_tokens_reserved"] = MAX_NEW_TOKENS
    return batch, info


def configure(delegate):
    assert delegate.contract["max_new_tokens"] == 1024
    requested = deepcopy(delegate._requested_config)
    requested.max_new_tokens = MAX_NEW_TOKENS
    safe, audit = checked_greedy_kwargs(delegate.model, requested)
    delegate._requested_config = requested
    delegate._checked_greedy_kwargs = checked_greedy_kwargs
    delegate.safe_kwargs = safe
    delegate.contract = deepcopy(delegate.contract)
    delegate.contract.update(max_new_tokens=MAX_NEW_TOKENS,
        effective_generation_config=safe["generation_config"].to_dict(),
        effective_greedy_audit=audit, budget_patch=deepcopy(PATCH))
    return delegate
