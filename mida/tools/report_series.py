"""Pure, source-key-preserving T4 summaries of three delivered CEMS reports.

This is a teacher/reference formatter, not a new trigger head or a visual model.
It consumes actual ``analyze_prefix`` output. It performs no I/O and neither
reads reference answers nor infers missing report cells from other categories.
"""
from datetime import datetime
from decimal import Decimal, InvalidOperation


FOCUS_PATHS = (
    ("Flooded area*", "None", "total"),
    ("Transportation", "Local Road", "affected"),
)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        return None
    return result if result.is_finite() and result >= 0 else None


def _time(value):
    if not isinstance(value, str):
        raise ValueError("Missing native timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError("Native timestamp requires timezone")
    return parsed


def select_focus(reports):
    """Select an exact, complete three-report series using fixed priority.

    The literal ``Flooded area*`` is never merged with ``Flooded area`` or
    ``Maximum flood extent**``. If it is incomplete, a complete local-road
    affected-length series may be selected instead; no missing value is zero.
    """
    if not isinstance(reports, (list, tuple)) or len(reports) != 3:
        raise ValueError("Exactly three delivered native reports are required")
    for path in FOCUS_PATHS:
        rows = [r.get("consequences", {}).get(path[0], {}).get(path[1], {}) for r in reports]
        units = [row.get("unit") for row in rows]
        if (isinstance(units[0], str) and units[0]
                and all(unit == units[0] for unit in units)
                and all(_number(row.get(path[2])) is not None for row in rows)):
            return {"native_path": list(path), "native_unit": units[0], "unit": units[0],
                    "reason": ("complete_exact_flood_series_first_priority" if path == FOCUS_PATHS[0]
                               else "complete_exact_local_road_series_flood_not_comparable")}
    raise ValueError("No complete exact-key/unit three-report focus")


def _trend(differences):
    a, b = differences
    if a == b == 0:
        return "stable"
    if a < 0 < b:
        return "rebound"
    if a > 0 > b:
        return "rise_then_fall"
    if a > 0 and b > 0:
        return "increasing"
    if a < 0 and b < 0:
        return "decreasing"
    return "nondecreasing" if min(a, b) >= 0 else "nonincreasing"


def _percentage(delta, baseline):
    return None if baseline == 0 else float(delta * Decimal(100) / baseline)


def summarize(analysis, focus):
    """Return separately scorable numeric fields from one actual analysis.

    Differences are recomputed with Decimal from native values, not copied
    from prose or from the analysis's cached trend/peak/difference fields.
    ``dates`` are acquisition dates; report availability is separately retained.
    """
    if analysis.get("future_values_used") is True:
        raise ValueError("Future-valued analysis is not admissible")
    unit = focus.get("native_unit", focus.get("unit"))
    if focus.get("unit", unit) != unit:
        raise ValueError("Conflicting focus units")
    matches = [s for s in analysis.get("series", [])
               if s.get("native_path") == focus.get("native_path")
               and s.get("native_unit") == unit]
    if len(matches) != 1:
        raise ValueError("Focus must resolve to one exact analysis series")
    points = matches[0].get("points", [])
    if len(points) != 3 or any(p.get("status") != "KNOWN" or _number(p.get("value")) is None for p in points):
        raise ValueError("Selected focus requires three known native values")
    acquired = [_time(p.get("acquisition_time")) for p in points]
    delivered = [_time(p.get("delivery_time")) for p in points]
    cutoff = _time(analysis["evidence_cutoff"]) if analysis.get("evidence_cutoff") else delivered[-1]
    if any(a > d or d > cutoff for a, d in zip(acquired, delivered)):
        raise ValueError("Report unavailable by evidence cutoff")
    if any(b <= a for a, b in zip(acquired, acquired[1:])) or any(b <= a for a, b in zip(delivered, delivered[1:])):
        raise ValueError("Nonmonotonic native three-report series")
    ids = [p.get("product_id") for p in points]
    if any(i is None for i in ids) or len({str(i) for i in ids}) != 3:
        raise ValueError("Three distinct native product identities are required")
    values = [_number(p["value"]) for p in points]
    differences = [b - a for a, b in zip(values, values[1:])]
    dates = [p["acquisition_time"][:10] for p in points]
    peak = max(values)
    peak_indices = [i for i, value in enumerate(values) if value == peak]
    return {
        "native_path": list(focus["native_path"]), "native_unit": unit, "unit": unit,
        "focus_reason": focus.get("reason"), "dates": dates,
        "acquisition_times": [p["acquisition_time"] for p in points],
        "delivery_times": [p["delivery_time"] for p in points],
        "product_ids": ids, "source_refs": [p.get("source_ref") for p in points],
        "values": [float(v) for v in values], "trend": _trend(differences),
        "adjacent_deltas": [float(d) for d in differences],
        "adjacent_pct_changes": [_percentage(d, a) for d, a in zip(differences, values)],
        "first_last_delta": float(values[-1] - values[0]),
        "first_last_pct_change": _percentage(values[-1] - values[0], values[0]),
        "last_pair_delta": float(differences[-1]),
        "last_pair_pct_change": _percentage(differences[-1], values[-2]),
        "observed_peak_value": float(peak), "observed_peak_date": dates[peak_indices[0]],
        "observed_peak_dates": [dates[i] for i in peak_indices],
        "observed_peak_product_ids": [ids[i] for i in peak_indices],
        "evidence_cutoff": analysis.get("evidence_cutoff"),
        "quantity_scope": "native_reported_impact_not_inferred_physical_recovery",
        "unknown_is_zero": False, "future_prediction": False,
    }
