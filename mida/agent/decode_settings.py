"""Validate explicit greedy generation settings for Qwen3.5."""
from copy import deepcopy

EXPLICIT = {
    "do_sample": False, "num_beams": 1, "max_new_tokens": 2048,
    "temperature": None, "top_p": None, "top_k": None,
    "repetition_penalty": 1.0, "use_cache": True,
}


def _verify(effective):
    mismatches = {key: getattr(effective, key, "MISSING") for key, expected in EXPLICIT.items()
                  if getattr(effective, key, "MISSING") != expected}
    mode = effective.get_generation_mode()
    if mismatches or str(mode).split(".")[-1] != "GREEDY_SEARCH":
        raise ValueError("Effective v5 greedy decoding contract failed: " + repr(mismatches) + "; " + str(mode))
    return mode


def checked_greedy_kwargs(model, requested):
    """Use actual installed prepare path; explicit kwargs have final priority."""
    effective, remaining = model._prepare_generation_config(deepcopy(requested), **EXPLICIT)
    mode = _verify(effective)
    if "use_model_defaults" in remaining:
        raise ValueError("Obsolete v4 use_model_defaults must never reach Qwen3.5 model kwargs")
    kwargs = {"generation_config": effective, **EXPLICIT}
    return kwargs, {"effective_mode": str(mode),
        "effective_parameters": dict(EXPLICIT), "model_forwards": 0,
        "actual_prepare_path": "Transformers_v5_prepare_generation_config_explicit_update_last",
        "obsolete_use_model_defaults_supplied": False,
        "direct_generate_kwargs_required": True,
        "no_retroactive_rescoring_or_retry": True}


def validate_model_inputs_before_attempt(model, moved_inputs, safe_kwargs):
    """Validate real model kwargs before assigning any model-forward attempt.

    No tensors are copied.  v5 preparation consumes decoding keys, while the
    remainder must be accepted by the actual model's kwargs validator.  The
    subsequent generate call uses the same inputs and explicit config/kwargs.
    """
    if "use_model_defaults" in safe_kwargs or "use_model_defaults" in moved_inputs:
        raise ValueError("Obsolete use_model_defaults is forbidden in v5 generation")
    requested = deepcopy(safe_kwargs["generation_config"])
    explicit = {key: value for key, value in safe_kwargs.items() if key != "generation_config"}
    effective, remaining = model._prepare_generation_config(requested, **moved_inputs, **explicit)
    _verify(effective)
    if effective.to_dict() != safe_kwargs["generation_config"].to_dict():
        raise ValueError("Actual moved-input generation config differs from frozen effective contract")
    model._validate_model_kwargs(dict(remaining))
    return {"status": "passed_before_model_attempt", "model_forwards": 0,
        "validated_model_kwarg_names": sorted(remaining),
        "obsolete_use_model_defaults_supplied": False}
