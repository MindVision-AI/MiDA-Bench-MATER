"""Calculations from the delivered prefix of official geospatial reports."""
from copy import deepcopy
from decimal import Decimal
from html import escape
import math

from mida.tools.report_fields import (
    REPORT_KEYS, comparisons, digest, flatten, time, valid_number,
)


ROLE = "official_native_report_evidence_not_model_prediction"


FLOOD_FIELDS = (("Flooded area*", "None", "total"), ("Flooded area", "None", "affected"))


AREA_FACTORS = {"ha": Decimal(10000), "m2": Decimal(1), "km2": Decimal(1000000)}


def _visible(reports, cutoff):
    """Do not inspect future consequence values, even for schema validation."""
    boundary = time(cutoff)
    visible = []
    for report in reports:
        if time(report["delivery_time"]) > boundary:
            continue
        if set(report) != REPORT_KEYS or time(report["acquisition_time"]) > time(report["delivery_time"]):
            raise ValueError("Invalid delivered native report")
        if (time(report["delivery_time"]) - time(report["acquisition_time"])).total_seconds() > 30 * 86400:
            raise ValueError("Late archived report is not timely evidence")
        if visible and (time(report["delivery_time"]) <= time(visible[-1]["delivery_time"])
                        or time(report["acquisition_time"]) <= time(visible[-1]["acquisition_time"])):
            raise ValueError("Nonmonotonic delivered prefix")
        visible.append(deepcopy(report))
    if not visible:
        raise ValueError("No official report delivered by cutoff")
    if len({row["product_id"] for row in visible}) != len(visible):
        raise ValueError("Duplicate delivered product identity")
    from shapely import wkt
    extents = [wkt.loads(row["product_extent"]) for row in visible]
    if any(g.is_empty or not g.is_valid or not g.equals(extents[0]) for g in extents):
        raise ValueError("Changed or invalid native spatial support")
    return visible


def analyze_prefix(reports, cutoff):
    visible = _visible(reports, cutoff)
    flat = [flatten(report) for report in visible]
    keys = sorted({key for rows in flat for key in rows})
    series = []
    for key in keys:
        units = sorted({rows[key]["unit"] for rows in flat if key in rows and rows[key]["unit_present"] and isinstance(rows[key]["unit"], str)})
        # An item without any declared unit is retained as UNKNOWN, not dropped.
        for unit in units or [None]:
            points = []
            for report, rows in zip(visible, flat):
                cell = rows.get(key)
                reason = ("missing_native_field" if cell is None or not cell["present"] else
                          "missing_unit" if not cell["unit_present"] or cell["unit"] is None else
                          "changed_unit" if cell["unit"] != unit else
                          "nonnumeric_or_invalid_native_value" if not valid_number(cell["value"]) else None)
                points.append({"product_id": report["product_id"], "acquisition_time": report["acquisition_time"],
                               "delivery_time": report["delivery_time"], "source_ref": "official-report:sha256:" + digest(report),
                               "status": "UNKNOWN" if reason else "KNOWN", "unknown_reason": reason,
                               "value": None if reason else cell["value"]})
            known = [p for p in points if p["status"] == "KNOWN"]
            differences = [float(Decimal(str(b["value"])) - Decimal(str(a["value"])))
                           if a["status"] == b["status"] == "KNOWN" else None for a, b in zip(points, points[1:])]
            peak = max((p["value"] for p in known), default=None)
            if len(points) < 3:
                trend = "INSUFFICIENT_PREFIX"
            elif len(known) != len(points):
                trend = "UNKNOWN"
            elif all(d == 0 for d in differences):
                trend = "stable"
            elif all(d >= 0 for d in differences):
                trend = "nondecreasing"
            elif all(d <= 0 for d in differences):
                trend = "nonincreasing"
            else:
                trend = "mixed"
            series.append({"native_path": list(key), "native_unit": unit, "points": points,
                           "adjacent_signed_changes": differences, "known_peak_value": peak,
                           "known_peak_product_ids": [p["product_id"] for p in known if p["value"] == peak],
                           "trend": trend, "peak_scope": "known_delivered_observations_only_not_continuous_physical_peak"})
    return {"source_semantics": ROLE, "evidence_cutoff": cutoff, "visible_report_count": len(visible),
            "full_T4_prefix_supported": len(visible) >= 3, "future_values_used": False,
            "adjacent_comparisons": [comparisons(a, b) for a, b in zip(visible, visible[1:])],
            "series": series, "unknown_is_zero": False, "physical_onset_or_intervention_claimed": False}


def chart_svg(analysis, area):
    """Actual SVG chart; each series has its own native-unit axis, unknowns are gaps."""
    # Current flood metric is highlighted; otherwise chart all exact area/affected series.
    selected = [s for s in analysis["series"] if area["status"] == "SUPPORTED"
                and s["native_path"] == area["native_path"] and s["native_unit"] == area["native_unit"]]
    if not selected:
        selected = [s for s in analysis["series"] if tuple(s["native_path"]) in FLOOD_FIELDS and s["native_unit"] in AREA_FACTORS]
    if not selected:
        selected = [s for s in analysis["series"] if s["native_path"][2] == "affected"] or analysis["series"]
    panels = []
    for index, series in enumerate(selected):
        panel_height = 220 + 14 * len(series["points"])
        y0 = 70 + index * panel_height
        values = [p["value"] for p in series["points"] if p["status"] == "KNOWN"]
        scale = max(values, default=0) or 1
        title = " / ".join(series["native_path"]) + " [" + str(series["native_unit"]) + "]"
        panels.append(f'<text x="20" y="{y0}">{escape(title)}</text>')
        last = None
        for n, point in enumerate(series["points"]):
            x = 100 + n * (650 / max(1, len(series["points"]) - 1))
            panels.append(f'<text x="{x:.3f}" y="{y0 + 165}" font-size="11">{n + 1}</text>')
            if point["status"] != "KNOWN":
                panels.append(f'<text x="{x:.3f}" y="{y0 + 100}">UNKNOWN</text>')
                last = None
                continue
            y = y0 + 145 - point["value"] / scale * 115
            if last:
                panels.append(f'<line x1="{last[0]:.3f}" y1="{last[1]:.3f}" x2="{x:.3f}" y2="{y:.3f}" stroke="#227da8" stroke-width="2"/>')
            panels.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="4" fill="#227da8"/><text x="{x:.3f}" y="{y - 10:.3f}">{escape(str(point["value"]))}</text>')
            last = (x, y)
        for n, point in enumerate(series["points"]):
            panels.append(f'<text x="20" y="{y0 + 190 + n * 14}" font-size="11">{escape(str(n + 1) + " = " + str(point["product_id"]) + "; delivered " + point["delivery_time"])}</text>')
    height = 80 + sum(220 + 14 * len(s["points"]) for s in selected)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="' + str(height) + '" viewBox="0 0 1000 ' + str(height) + '"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="15" fill="#20252a"><text x="20" y="25">Official reported evidence — NOT model prediction; UNKNOWN is not zero</text>' + "".join(panels) + '</g></svg>')


FOCUS_PATHS = (('Flooded area*', 'None', 'total'), ('Transportation', 'Local Road', 'affected'))


def select_focus(reports):
    if len(reports) != 4:
        raise ValueError('Exactly four reports required; never truncate to three')
    for path in FOCUS_PATHS:
        cells = [r.get('consequences', {}).get(path[0], {}).get(path[1], {}) for r in reports]
        units = [c.get('unit') for c in cells]
        if (isinstance(units[0], str) and units[0] and len(set(units)) == 1
                and all(type(c.get(path[2])) in (int, float) and math.isfinite(c[path[2]]) and c[path[2]] >= 0 for c in cells)):
            return {'native_path': list(path), 'native_unit': units[0], 'unit': units[0],
                    'reason': 'first_complete_exact_native_key_unit_across_all_four_reports'}
    raise ValueError('No complete four-report exact-key/unit focus; UNKNOWN is not zero')


def _trend(deltas):
    if all(d == 0 for d in deltas): return 'stable'
    if all(d > 0 for d in deltas): return 'increasing'
    if all(d < 0 for d in deltas): return 'decreasing'
    if all(d >= 0 for d in deltas): return 'nondecreasing'
    if all(d <= 0 for d in deltas): return 'nonincreasing'
    signs = [1 if d > 0 else -1 for d in deltas if d]
    return 'decline_then_rebound' if signs == sorted(signs) else 'rise_then_fall' if signs == sorted(signs, reverse=True) else 'mixed'


def summarize(analysis, focus):
    """Four real reports, all native dates/units; Decimal arithmetic from points."""
    if analysis.get('future_values_used') is not False or analysis.get('visible_report_count') != 4:
        raise ValueError('Exactly four visible reports with no future values required')
    matches = [s for s in analysis['series'] if s['native_path'] == focus['native_path'] and s['native_unit'] == focus['native_unit']]
    if len(matches) != 1:
        raise ValueError('One exact focus series required')
    points = matches[0]['points']
    if len(points) != 4 or any(p['status'] != 'KNOWN' or type(p['value']) not in (int, float)
                            or not math.isfinite(p['value']) or p['value'] < 0 for p in points):
        raise ValueError('Four known native values required; no zero fill')
    cutoff = time(analysis['evidence_cutoff'])
    if any(time(p['acquisition_time']) > time(p['delivery_time']) or time(p['delivery_time']) > cutoff for p in points):
        raise ValueError('Future or unavailable report')
    if (len({p['product_id'] for p in points}) != 4 or
            any(time(b['acquisition_time']) <= time(a['acquisition_time']) or time(b['delivery_time']) <= time(a['delivery_time'])
                for a, b in zip(points, points[1:]))):
        raise ValueError('Unique ordered native reports required')
    values = [Decimal(str(p['value'])) for p in points]
    deltas = [b - a for a, b in zip(values, values[1:])]
    pct = lambda delta, baseline: None if baseline == 0 else float(100 * delta / baseline)
    peak = max(values)
    return {'native_path': list(focus['native_path']), 'native_unit': focus['native_unit'], 'unit': focus['native_unit'],
        'report_count': 4, 'product_ids': [p['product_id'] for p in points],
        'acquisition_times': [p['acquisition_time'] for p in points], 'delivery_times': [p['delivery_time'] for p in points],
        'dates': [p['acquisition_time'][:10] for p in points], 'source_refs': [p['source_ref'] for p in points],
        'values': [float(v) for v in values], 'adjacent_deltas': [float(d) for d in deltas],
        'adjacent_pct_changes': [pct(d, a) for d, a in zip(deltas, values)], 'trend': _trend(deltas),
        'first_last_delta': float(values[-1] - values[0]), 'first_last_pct_change': pct(values[-1] - values[0], values[0]),
        'last_pair_delta': float(deltas[-1]), 'last_pair_pct_change': pct(deltas[-1], values[-2]),
        'observed_peak_value': float(peak), 'observed_peak_dates': [p['acquisition_time'][:10] for p, v in zip(points, values) if v == peak],
        'observed_peak_product_ids': [p['product_id'] for p, v in zip(points, values) if v == peak],
        'evidence_cutoff': analysis['evidence_cutoff'], 'unknown_is_zero': False, 'future_prediction': False,
        'quantity_scope': 'same_native_reported_impact_not_physical_onset_or_passability'}
