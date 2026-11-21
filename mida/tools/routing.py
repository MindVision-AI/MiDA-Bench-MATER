"""Pure, source-referenced OSM topology and explicit edge-avoidance scenarios.

No I/O, model, gold, network, road-state inference or dispatch. Paths are on a
possibly incomplete map snapshot. Removed edges are declared scenario inputs;
remaining edges are not asserted open. Hospital tags do not prove emergency
service, opening, capacity, an entrance or access across the snapping gap.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime
import hashlib
import heapq
import json
import math
import unicodedata

from mida import protocol_ids

VERSION = protocol_ids.ROUTING_GRAPH
EARTH_RADIUS_M = 6371008.8
DRIVABLE = frozenset({"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service", "road"})
REJECT_ACCESS = frozenset({"no", "private"})


def require(test, message):
    if not test: raise ValueError(message)
def canonical(value): return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
def digest(value): return hashlib.sha256(canonical(value).encode()).hexdigest()
def finite(value, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum, "finite_numeric_value_required")
    return float(value)
def identifier(kind, value):
    require(not isinstance(value, bool) and isinstance(value, (str, int)) and bool(str(value)), "explicit_OSM_identifier_required")
    value = str(value)
    require(":" not in value or value.startswith(kind + ":"), "OSM_identifier_kind_mismatch")
    return value if value.startswith(kind + ":") else kind + ":" + value
def coordinates(lon, lat):
    lon, lat = finite(lon, -180), finite(lat, -90)
    require(lon <= 180 and lat <= 90, "WGS84_coordinate_out_of_range")
    return [lon, lat]
def haversine_m(left, right):
    left, right = coordinates(*left), coordinates(*right)
    lon1, lat1, lon2, lat2 = map(math.radians, (*left, *right))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1., max(0., a))))
def flags():
    return {"unknown_passability": True, "road_safety_certified": False, "hospital_capacity_known": False,
        "hospital_current_operation_verified": False, "travel_time_available": False, "dispatch_authorized": False,
        "new_model_calls": 0, "gold_read": False, "graph_complete": False}
def refs(value):
    require(isinstance(value, (list, tuple)) and value and all(isinstance(v, str) and v.strip() for v in value), "explicit_nonempty_source_refs_required")
    return list(dict.fromkeys(value))


def _elements(raw):
    """Merge body and recurse skeleton repetitions, not missing way-node gaps."""
    require(isinstance(raw, dict) and isinstance(raw.get("elements"), list), "OSM_JSON_elements_required")
    result = {}
    for value in raw["elements"]:
        require(isinstance(value, dict) and value.get("type") in {"node", "way", "relation"}, "supported_OSM_element_type_required")
        key = identifier(value["type"], value["id"])
        existing = result.setdefault(key, {"type": value["type"], "id": str(value["id"])})
        for name in ("lon", "lat", "nodes", "members", "center"):
            if name in value:
                require(name not in existing or existing[name] == value[name], "conflicting_same_OSM_element_definition")
                existing[name] = deepcopy(value[name])
        tags = value.get("tags", {})
        require(isinstance(tags, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in tags.items()), "OSM_tags_must_be_strings")
        for name, text in tags.items():
            require(name not in existing.setdefault("tags", {}) or existing["tags"][name] == text, "conflicting_same_OSM_element_tags")
            existing["tags"][name] = text
        for name in ("timestamp", "version", "changeset", "user", "uid", "visible"):
            if name in value:
                require(name not in existing.setdefault("metadata", {}) or existing["metadata"][name] == value[name], "conflicting_same_OSM_element_metadata")
                existing["metadata"][name] = deepcopy(value[name])
    return result


def _way_center(value, nodes):
    ids = [identifier("node", v) for v in value.get("nodes", [])]
    if not ids or any(v not in nodes for v in ids): return None
    points = [nodes[v] for v in ids]
    if len(points) >= 4 and points[0] == points[-1]:
        # Centroid of supplied lon/lat polygon, not an entrance or metric area.
        x0, y0 = points[0]; shifted = [(x - x0, y - y0) for x, y in points]
        cross = [a[0] * b[1] - b[0] * a[1] for a, b in zip(shifted, shifted[1:])]
        total = sum(cross)
        if abs(total) > 1e-20:
            point = [x0 + sum((a[0] + b[0]) * c for a, b, c in zip(shifted, shifted[1:], cross)) / (3 * total),
                y0 + sum((a[1] + b[1]) * c for a, b, c in zip(shifted, shifted[1:], cross)) / (3 * total)]
            return coordinates(*point), "centroid_of_supplied_WGS84_way_polygon_not_entrance"
    return [sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)], "mean_of_supplied_way_vertices_not_entrance"


def _name(value): return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
def _same_hospital(left, right, distance):
    common_name = bool(_name(left["name"])) and _name(left["name"]) == _name(right["name"])
    member = left["source_id"] in right["member_source_ids"] or right["source_id"] in left["member_source_ids"]
    identity = any(left["tags"].get(k) and left["tags"].get(k) == right["tags"].get(k) for k in ("wikidata", "wikimedia_commons"))
    return (common_name or member or identity) and haversine_m(left["coordinates"], right["coordinates"]) <= distance


def parse_osm(osm, *, source_refs, snapshot_time=None, hospital_dedup_distance_m=60):
    """Parse already supplied Overpass out-body/recurse records; no fetching.

    Junctions require shared native node IDs. Conditional access, unhandled
    one-way values and turn-restriction relations are inventoried, not invented.
    Hospital relation centers must be in the actual source JSON.
    """
    source_refs = refs(source_refs); distance = finite(hospital_dedup_distance_m)
    if snapshot_time is not None:
        parsed = datetime.fromisoformat(snapshot_time.replace("Z", "+00:00"))
        require(parsed.tzinfo is not None and parsed.utcoffset() is not None, "explicit_snapshot_timezone_required")
    elements = _elements(osm); nodes = {}
    for key, value in elements.items():
        if value["type"] == "node" and "lon" in value and "lat" in value:
            nodes[key] = coordinates(value["lon"], value["lat"])
    edges, skipped, hospitals = [], Counter(), []
    for key, value in sorted(elements.items()):
        kind, tags = value["type"], value.get("tags", {})
        if tags.get("amenity") == "hospital" or tags.get("healthcare") == "hospital":
            center = None
            if kind == "node" and key in nodes: center = nodes[key], "source_OSM_node_not_verified_entrance"
            elif "center" in value: center = coordinates(value["center"]["lon"], value["center"]["lat"]), "source_OSM_center_proxy_not_verified_entrance"
            elif kind == "way": center = _way_center(value, nodes)
            if center is None: skipped["hospital_without_supported_center_not_fabricated"] += 1
            else:
                members = [identifier(v["type"], v["ref"]) for v in value.get("members", []) if v.get("type") in {"node", "way", "relation"}]
                hospitals.append({"source_id": key, "source_type": kind, "name": tags.get("name", ""), "tags": deepcopy(tags),
                    "source_metadata": deepcopy(value.get("metadata", {})),
                    "coordinates": center[0], "coordinate_basis": center[1], "member_source_ids": sorted(set(members)),
                    "facility_identity_or_current_emergency_service_certified": False})
        if kind == "relation" and tags.get("type") == "restriction": skipped["turn_restriction_relation_not_implemented"] += 1
        if kind != "way" or "highway" not in tags: continue
        if tags["highway"] not in DRIVABLE:
            skipped["non_whitelisted_drivable_highway"] += 1; continue
        if any(tags.get(k, "").strip().casefold() in REJECT_ACCESS for k in ("access", "vehicle", "motor_vehicle", "motorcar")):
            skipped["explicit_no_or_private_vehicle_access"] += 1; continue
        if any(k.split(":", 1)[0] in {"access", "vehicle", "motor_vehicle", "motorcar"} and
                any(part in {"forward", "backward"} for part in k.split(":")[1:]) for k in tags):
            skipped["directional_vehicle_access_not_resolved_whole_way_excluded"] += 1; continue
        if any(k.endswith(":conditional") for k in tags):
            skipped["conditional_access_or_direction_not_resolved"] += 1; continue
        if tags["highway"] == "motorway_link" and "oneway" not in tags:
            skipped["motorway_link_without_explicit_oneway_excluded"] += 1; continue
        implied_oneway = tags["highway"] == "motorway" or tags.get("junction") in {"roundabout", "circular"}
        direction = tags.get("oneway", "yes" if implied_oneway else "no").strip().casefold()
        if direction not in {"yes", "1", "true", "-1", "reverse", "no", "0", "false"}:
            skipped["unknown_oneway_semantics"] += 1; continue
        ids = [identifier("node", v) for v in value.get("nodes", [])]
        for index, (left, right) in enumerate(zip(ids, ids[1:])):
            if left not in nodes or right not in nodes:
                skipped["missing_consecutive_node_segment_not_bridged"] += 1; continue
            length = haversine_m(nodes[left], nodes[right])
            if left == right or length <= 0: skipped["zero_length_segment"] += 1; continue
            pairs = [(right, left)] if direction in {"-1", "reverse"} else [(left, right)]
            if direction in {"no", "0", "false"}: pairs.append((right, left))
            for origin, target in pairs:
                edges.append({"edge_id": f"{key}:segment:{index}:{origin}>{target}", "way_id": key, "segment_index": index,
                    "from": origin, "to": target, "length_m": length, "coordinates": [nodes[origin], nodes[target]],
                    "source_tags": deepcopy(tags), "source_metadata": deepcopy(value.get("metadata", {})), "unknown_passability": True})
    # Conservative deterministic non-transitive grouping: each alias must match
    # the representative within the frozen distance, not a proximity chain.
    groups = []
    for item in sorted(hospitals, key=lambda h: ({"relation": 0, "way": 1, "node": 2}[h["source_type"]], h["source_id"])):
        group = next((g for g in groups if _same_hospital(g[0], item, distance)), None)
        if group is None: groups.append([item])
        else: group.append(item)
    candidates = [{"hospital_id": group[0]["source_id"], "name": group[0]["name"], "coordinates": group[0]["coordinates"],
        "coordinate_basis": group[0]["coordinate_basis"], "tags": deepcopy(group[0]["tags"]), "source_ids": sorted(h["source_id"] for h in group),
        "aliases": deepcopy(group), "deduplication_is_candidate_identity_not_physical_facility_certification": True,
        "hospital_capacity": None, "hospital_current_operation_verified": False, "entrance_or_last_metre_access_verified": False} for group in groups]
    used = {edge[k] for edge in edges for k in ("from", "to")}
    return {"version": VERSION, "source_refs": source_refs, "snapshot_time": snapshot_time,
        "coordinate_frame": "WGS84_longitude_latitude", "nodes": {key: {"node_id": key, "coordinates": nodes[key],
            "source_tags": deepcopy(elements[key].get("tags", {})), "source_metadata": deepcopy(elements[key].get("metadata", {}))} for key in sorted(used)},
        "edges": sorted(edges, key=lambda e: e["edge_id"]), "hospital_candidates": sorted(candidates, key=lambda h: h["hospital_id"]),
        "hospital_dedup_distance_m": distance, "skipped": dict(skipped), "distance_method": "haversine_sphere_radius_6371008.8_m_not_survey_or_travel_time",
        "junction_rule": "only_shared_native_OSM_node_ID_no_geometric_crossing_connection", "turn_restrictions_fully_implemented": False,
        "hospital_tags_are_not_current_service_or_patient_capacity": True, **flags()}


def nearest_node(graph, longitude, latitude, *, max_snap_distance_m=1000):
    """Return a map-node candidate and its gap; never insert an off-road edge."""
    point, threshold = coordinates(longitude, latitude), finite(max_snap_distance_m)
    choices = sorted((haversine_m(point, node["coordinates"]), key) for key, node in graph["nodes"].items())
    gap, node = choices[0] if choices else (None, None)
    snapped = node if gap is not None and gap <= threshold else None
    return {"version": VERSION, "source_refs": refs(graph["source_refs"]), "query_coordinates": point,
        "nearest_candidate_node_id": node, "gap_m": gap, "max_snap_distance_m": threshold, "snapped_node_id": snapped,
        "status": "within_declared_snap_distance" if snapped else "no_node_within_declared_snap_distance",
        "node_coordinates": None if node is None else deepcopy(graph["nodes"][node]["coordinates"]),
        "offroad_connecting_edge_created": False, "gap_traversability_verified": False, **flags()}


def _path(graph, origin, target, avoid_ways, avoid_edges):
    if origin not in graph["nodes"] or target not in graph["nodes"]:
        return {"status": "endpoint_not_in_supplied_road_graph", "node_ids": [], "edge_ids": [], "way_ids": [], "coordinates": [], "length_m": None}
    adjacency = {}
    for edge in graph["edges"]:
        require(edge["from"] in graph["nodes"] and edge["to"] in graph["nodes"] and finite(edge["length_m"]) > 0, "valid_positive_graph_edges_required")
        if edge["way_id"] not in avoid_ways and edge["edge_id"] not in avoid_edges:
            adjacency.setdefault(edge["from"], []).append(edge)
    queue, best, chosen = [(0., (), origin, (origin,))], set(), None
    while queue:
        length, edge_ids, current, node_ids = heapq.heappop(queue)
        if current in best: continue
        best.add(current)
        if current == target: chosen = length, edge_ids, node_ids; break
        for edge in sorted(adjacency.get(current, []), key=lambda e: e["edge_id"]):
            if edge["to"] not in best:
                total = length + edge["length_m"]; require(math.isfinite(total), "path_length_overflow")
                heapq.heappush(queue, (total, edge_ids + (edge["edge_id"],), edge["to"], node_ids + (edge["to"],)))
    if chosen is None:
        return {"status": "unreachable_in_supplied_graph", "node_ids": [], "edge_ids": [], "way_ids": [], "coordinates": [], "length_m": None}
    length, edge_ids, node_ids = chosen; by_edge = {e["edge_id"]: e for e in graph["edges"]}
    return {"status": "path_in_supplied_graph_only", "node_ids": list(node_ids), "edge_ids": list(edge_ids),
        "way_ids": [by_edge[e]["way_id"] for e in edge_ids], "coordinates": [deepcopy(graph["nodes"][n]["coordinates"]) for n in node_ids],
        "length_m": length}


def route(graph, origin, target, *, avoid_way_ids=(), avoid_edge_ids=()):
    """Baseline and scenario routes. Avoidance is NOT an observed closure.

    Unknown avoid IDs are errors, not a silently unchanged scenario. Individual
    edge avoidance affects that directed edge only; way avoidance all segments
    and directions. No missing graph path proves real isolation.
    """
    require(graph["version"] == VERSION, "matching_source_graph_version_required")
    require(isinstance(avoid_way_ids, (list, tuple)) and isinstance(avoid_edge_ids, (list, tuple)) and
        all(isinstance(v, str) and v for v in avoid_edge_ids), "explicit_avoid_ID_lists_required")
    origin, target = identifier("node", origin), identifier("node", target)
    ways = {identifier("way", v) for v in avoid_way_ids}; edges = set(avoid_edge_ids)
    require(ways <= {e["way_id"] for e in graph["edges"]} and edges <= {e["edge_id"] for e in graph["edges"]}, "scenario_avoid_ID_not_in_supplied_graph")
    require(len({e["edge_id"] for e in graph["edges"]}) == len(graph["edges"]), "unique_stable_graph_edge_IDs_required")
    baseline = _path(graph, origin, target, set(), set()); conditional = _path(graph, origin, target, ways, edges)
    return {"version": VERSION, "source_refs": refs(graph["source_refs"]), "graph_sha256": digest(graph), "origin": origin, "target": target,
        "status": "conditional_candidate_path_in_supplied_graph" if conditional["length_m"] is not None else conditional["status"],
        "baseline_route": baseline, "conditional_route": conditional, "avoided_way_ids": sorted(ways), "avoided_edge_ids": sorted(edges),
        "scenario_avoidance_is_observed_closure": False, "remaining_edges_asserted_open": False,
        "length_change_m": None if baseline["length_m"] is None or conditional["length_m"] is None else conditional["length_m"] - baseline["length_m"],
        "hospital_endpoint_identity_or_entrance_verified_by_route": False, "no_path_is_real_world_isolation": False,
        "snapshot_time": graph["snapshot_time"], **flags()}
