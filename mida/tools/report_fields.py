"""Exact-source evolving CEMS evidence prefixes and numeric references.

This module never infers physical onset, policy, intervention, or new visual
labels. Missing fields and changed units remain unknown. Source strings remain
exact, including stars and trailing spaces in native consequence names.
"""
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import math

REPORT_KEYS = {"product_id", "acquisition_time", "delivery_time", "consequences",
               "mapping_type", "sensor_resolution", "product_extent"}
SEMANTICS = (
    "A step is an official evidence update available at its documented delivery time. "
    "It is not physical onset. Every report shown was acquired and delivered by the cutoff. "
    "Values, categories and units are the native report table. Compare only identical native "
    "category, item, field and unit keys. Missing values, NA, or changed units are unknown, "
    "never zero. Reported burden can change with source interpretation or inventory coverage. "
    "Sensor differences are quality metadata. A numeric change is not an intervention decision."
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def time(value):
    if not isinstance(value, str):
        raise ValueError("Missing timestamp")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.utcoffset() is None:
        raise ValueError("Timestamp requires timezone")
    return result


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_reports(reports, max_delay_days=30):
    """Reject changed support, duplicate identity, or future/late evidence."""
    from shapely import wkt
    if len(reports) < 3:
        raise ValueError("At least three native reports required")
    seen = set()
    first_extent = None
    previous_acquisition = previous_delivery = None
    for report in reports:
        if set(report) != REPORT_KEYS:
            raise ValueError("Unrecognized report schema or derived answer field")
        if report["product_id"] in seen:
            raise ValueError("Duplicate report identity")
        seen.add(report["product_id"])
        acquisition, delivery = time(report["acquisition_time"]), time(report["delivery_time"])
        if acquisition > delivery:
            raise ValueError("Acquisition after delivery")
        delay = (delivery - acquisition).total_seconds() / 86400
        if delay > max_delay_days:
            raise ValueError("Archive reingestion or late delivery")
        if previous_delivery is not None and (delivery <= previous_delivery or acquisition <= previous_acquisition):
            raise ValueError("Nonmonotonic native acquisition or delivery")
        extent = wkt.loads(report["product_extent"])
        if extent.is_empty or not extent.is_valid:
            raise ValueError("Invalid native product extent")
        if first_extent is None:
            first_extent = extent
        elif not first_extent.equals(extent):
            raise ValueError("Product extent changed")
        previous_acquisition, previous_delivery = acquisition, delivery
    return True


def public_prefix(sequence, step_index):
    reports = sequence["reports"]
    validate_reports(reports)
    if not 0 <= step_index < len(reports):
        raise ValueError("Step index out of bounds")
    current = reports[step_index]
    cutoff = time(current["delivery_time"])
    prefix = [deepcopy(report) for report in reports
              if time(report["delivery_time"]) <= cutoff and time(report["acquisition_time"]) <= cutoff]
    if prefix != reports[:step_index + 1]:
        raise ValueError("Cutoff is not the exact delivered native prefix")
    return {
        "episode_id": f'{sequence["event_id"]}:{sequence["aoi_id"]}:delivery-step:{step_index}',
        "sequence_id": sequence["sequence_id"], "event_id": sequence["event_id"],
        "aoi_id": sequence["aoi_id"], "step_index": step_index,
        "evidence_cutoff": current["delivery_time"],
        "observation_semantics": SEMANTICS,
        "reports": prefix,
        "current_report_product_id": current["product_id"],
    }


def flatten(report):
    values = {}
    for category, items in report["consequences"].items():
        for item, row in items.items():
            for field in ("total", "affected"):
                values[(category, item, field)] = {
                    "present": field in row, "value": row.get(field),
                    "unit_present": "unit" in row, "unit": row.get("unit"),
                }
    return values


def comparisons(previous, current):
    before, after = flatten(previous), flatten(current)
    result = []
    for key in sorted(set(before) | set(after)):
        old, new = before.get(key), after.get(key)
        reason = None
        if old is None or not old["present"]:
            reason = "missing_previous_field"
        elif new is None or not new["present"]:
            reason = "missing_current_field"
        elif not old["unit_present"] or not new["unit_present"]:
            reason = "missing_unit"
        elif old["unit"] != new["unit"]:
            reason = "changed_unit"
        elif not valid_number(old["value"]) or not valid_number(new["value"]):
            reason = "nonnumeric_or_invalid_native_value"
        delta = None if reason else Decimal(str(new["value"])) - Decimal(str(old["value"]))
        result.append({
            "native_path": list(key),
            "previous_value": None if old is None else old["value"],
            "current_value": None if new is None else new["value"],
            "previous_unit": None if old is None else old["unit"],
            "current_unit": None if new is None else new["unit"],
            "status": "UNKNOWN" if reason else "KNOWN",
            "unknown_reason": reason,
            "delta": None if reason else float(delta),
            "change": "UNKNOWN" if reason else ("increase" if delta > 0 else "decrease" if delta < 0 else "unchanged"),
            "previous_product_id": previous["product_id"],
            "current_product_id": current["product_id"],
            "scope": "source_reported_numeric_change_not_physical_onset_or_action",
        })
    return result


def aggregate_affected_comparisons(previous, current):
    """Native category sums require complete identical item/unit memberships.

    This is a reporting-burden diagnostic, not an opportunity or task label.
    Source totals changing are retained as a coverage warning.
    """
    result = []
    categories = sorted(set(previous["consequences"]) | set(current["consequences"]))
    for category in categories:
        left = previous["consequences"].get(category)
        right = current["consequences"].get(category)
        reason = None
        if not left or not right:
            reason = "missing_category"
        elif set(left) != set(right):
            reason = "native_item_membership_changed"
        elif any(row.get("unit") is None for rows in (left, right) for row in rows.values()):
            reason = "missing_unit"
        elif any(left[item]["unit"] != right[item]["unit"] for item in left):
            reason = "changed_unit"
        elif any(not valid_number(row.get("affected")) for rows in (left, right) for row in rows.values()):
            reason = "incomplete_or_invalid_affected_values"
        if reason:
            result.append({"native_category": category, "status": "UNKNOWN", "unknown_reason": reason,
                           "delta_by_native_unit": None, "change_by_native_unit": None})
            continue
        before, after = {}, {}
        for item in left:
            unit = left[item]["unit"]
            before[unit] = before.get(unit, Decimal(0)) + Decimal(str(left[item]["affected"]))
            after[unit] = after.get(unit, Decimal(0)) + Decimal(str(right[item]["affected"]))
        delta = {unit: after[unit] - before[unit] for unit in before}
        inventory_changed = any(left[item].get("total") != right[item].get("total") for item in left)
        result.append({"native_category": category, "status": "KNOWN", "unknown_reason": None,
                       "previous_by_native_unit": {u: float(v) for u, v in before.items()},
                       "current_by_native_unit": {u: float(v) for u, v in after.items()},
                       "delta_by_native_unit": {u: float(v) for u, v in delta.items()},
                       "change_by_native_unit": {u: "increase" if v > 0 else "decrease" if v < 0 else "unchanged" for u, v in delta.items()},
                       "native_inventory_total_changed": inventory_changed})
    return result


def evaluate_reference_prediction(prediction, reference):
    """Strict identity evaluation for future structured numeric predictions.

    Contract: list of {native_path:[category,item,field],change:...}. Unknown
    reference cells are excluded, never treated as negative. No text mapper.
    """
    if not isinstance(prediction, dict) or set(prediction) != {"comparisons"} or not isinstance(prediction["comparisons"], list):
        return {"valid": False, "error": "prediction_schema"}
    expected = {tuple(row["native_path"]): row for row in reference}
    parsed = {}
    for row in prediction["comparisons"]:
        if not isinstance(row, dict) or set(row) != {"native_path", "change"} or not isinstance(row["native_path"], list):
            return {"valid": False, "error": "comparison_schema"}
        if len(row["native_path"]) != 3 or not all(isinstance(x, str) for x in row["native_path"]):
            return {"valid": False, "error": "native_path"}
        key = tuple(row["native_path"])
        if key in parsed or key not in expected or row["change"] not in {"increase", "decrease", "unchanged", "UNKNOWN"}:
            return {"valid": False, "error": "identity_or_label"}
        parsed[key] = row["change"]
    known = {key: row for key, row in expected.items() if row["status"] == "KNOWN"}
    correct = sum(parsed.get(key) == row["change"] for key, row in known.items())
    return {"valid": True, "known_reference_cells": len(known),
            "unknown_reference_cells_excluded": len(expected) - len(known),
            "correct_known_cells": correct, "missing_known_cells": len(set(known) - set(parsed)),
            "known_cell_accuracy": correct / len(known) if known else None,
            "exact_known_cell_match": correct == len(known)}
