"""Build compact tool responses for model context.

The ledger retains full responses, and long product extents are available
through same-session detail lookups.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib

from mida import protocol_ids
from mida.tools.runtime import digest, require

VERSION = protocol_ids.TOOL_RECEIPT
LONG_WKT_CHARACTERS = 512


def _escape(value):
    return str(value).replace("~", "~0").replace("/", "~1")


def model_view(full_response):
    """Format tool results for model context.

    Retain every result field and array in its original type/order. Only long
    product_extent strings become source-bound descriptors. Top-level SHA and
    verbose omission receipts are retained by the caller's full sidecar; their
    opaque source identities and the evidence-ref receipt key remain visible.
    """
    require(isinstance(full_response, dict), "full_runtime_response_required")
    result = {key: deepcopy(value) for key, value in full_response.items()
              if key not in {"source_refs", "projection"}}
    sources = full_response.get("source_refs", [])
    require(isinstance(sources, list) and all(isinstance(s, dict) and isinstance(s.get("source_id"), str)
                                             and s["source_id"] for s in sources), "opaque_source_IDs_required")
    identifiers = [s["source_id"] for s in sources]
    require(len(identifiers) == len(set(identifiers)), "duplicate_source_IDs_forbidden")
    result["source_ids"] = sorted(identifiers)
    omissions = full_response.get("projection", {}).get("omitted_fields", [])
    require(isinstance(omissions, list), "projection_omission_list_required")
    result["source_view"] = {"is_summary": True, "omitted_field_count": len(omissions),
                             "full_source_readable_via": "evidence.read_detail"}
    reference = full_response.get("evidence_ref")
    if reference is not None:
        require(isinstance(reference, str) and reference, "runtime_evidence_ref_required")
        result["receipt_ref"] = reference
    result["wire_version"] = VERSION

    def walk(value, address=""):
        if isinstance(value, dict):
            projected = {}
            for key, child in value.items():
                child_pointer = address + "/" + _escape(key)
                if key == "product_extent" and isinstance(child, str) and len(child) > LONG_WKT_CHARACTERS:
                    require(reference is not None, "source_ref_required_for_externalized_geometry")
                    projected[key] = {
                        "representation": "native_WKT_text_in_full_source_ledger",
                        "source_evidence_ref": reference, "json_pointer": child_pointer,
                        "character_count": len(child), "sha256": hashlib.sha256(child.encode("utf-8")).hexdigest(),
                        "read_via": "evidence.read_detail",
                    }
                else:
                    projected[key] = walk(child, child_pointer)
            return projected
        if isinstance(value, list):
            return [walk(child, address + "/" + str(index)) for index, child in enumerate(value)]
        return deepcopy(value)

    if "result" in result:
        result["result"] = walk(full_response["result"])
    return result


def wire_sidecar(full_response):
    """Full receipt for offline projection or one actual live dispatch."""
    wire = model_view(full_response)
    return {"version": VERSION, "receipt_ref": full_response.get("evidence_ref"),
            "full_response_sha256": digest(full_response), "wire_response_sha256": digest(wire),
            "full_response": deepcopy(full_response), "projection_policy":
            "all_result_measurements_preserved_only_long_product_extent_text_externalized",
            "long_WKT_threshold_characters": LONG_WKT_CHARACTERS}
