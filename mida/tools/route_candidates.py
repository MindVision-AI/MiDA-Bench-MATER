"""Independent checks for source-graph, model-conditioned routing examples.

Checks baseline and avoidance routes against a directed NetworkX multigraph
and its native node and edge geometry.
"""
from __future__ import annotations

import math

from mida import protocol_ids
from mida.tools import routing as routing


VERSION = protocol_ids.ROUTING_AUDIT
LENGTH_ABSOLUTE_TOLERANCE_M = 1e-6


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, *, positive=False):
    _require(type(value) in (int, float) and math.isfinite(value), "finite_numeric_length_required")
    _require(value > 0 if positive else value >= 0, "positive_source_edge_or_nonnegative_path_length_required")
    return float(value)


def _point(value):
    _require(isinstance(value, (list, tuple)) and len(value) == 2, "native_WGS84_point_required")
    _require(all(type(v) in (int, float) and math.isfinite(v) for v in value), "finite_WGS84_coordinates_required")
    _require(-180 <= value[0] <= 180 and -90 <= value[1] <= 90, "native_WGS84_point_out_of_range")
    return list(value)


def _geometry_length(coordinates):
    """Recompute spherical distances locally, independent of saved lengths."""
    total = 0.0
    for left, right in zip(coordinates, coordinates[1:]):
        lon1, lat1 = map(math.radians, _point(left))
        lon2, lat2 = map(math.radians, _point(right))
        value = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
        total += 2 * 6371008.8 * math.asin(math.sqrt(min(1.0, max(0.0, value))))
    _require(math.isfinite(total), "finite_geometry_length_required")
    return total


def _same_length(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=LENGTH_ABSOLUTE_TOLERANCE_M)


def _check_path(path, graph, by_edge, origin, target, expected, avoided):
    _require(isinstance(path, dict), "baseline_and_conditional_route_objects_required")
    for key in ("node_ids", "edge_ids", "way_ids", "coordinates"):
        _require(isinstance(path.get(key), list), "explicit_path_arrays_required")
    if expected is None:
        _require(path.get("length_m") is None and all(not path[key] for key in ("node_ids", "edge_ids", "way_ids", "coordinates")),
                 "unreachable_route_must_have_null_length_and_empty_path")
        return {"passed": True, "path_exists": False, "NetworkX_length_m": None,
                "saved_length_m": None, "edge_length_sum_m": None,
                "geometry_length_m": None, "avoided_edge_intersections": []}

    length = _number(path.get("length_m"))
    _require(_same_length(length, expected), "saved_path_is_not_NetworkX_shortest_distance")
    nodes, edge_ids = path["node_ids"], path["edge_ids"]
    _require(len(nodes) == len(edge_ids) + 1 and nodes[0] == origin and nodes[-1] == target,
             "path_endpoints_and_edge_node_cardinality_must_match")
    _require(all(isinstance(edge_id, str) and edge_id in by_edge for edge_id in edge_ids), "path_edge_not_in_source_graph")
    _require(not set(edge_ids).intersection(avoided), "conditional_path_traverses_model_avoided_directed_edge")
    _require(all(isinstance(node, str) and node in graph["nodes"] for node in nodes), "path_node_not_in_source_graph")
    _require(path["coordinates"] == [graph["nodes"][node]["coordinates"] for node in nodes],
             "path_geometry_must_match_native_graph_nodes_without_snap_gap")
    _require(path["way_ids"] == [by_edge[edge_id]["way_id"] for edge_id in edge_ids], "path_way_ids_do_not_match_native_edges")
    for index, edge_id in enumerate(edge_ids):
        edge = by_edge[edge_id]
        _require([edge["from"], edge["to"]] == nodes[index:index + 2], "path_violates_native_directed_edge_orientation")
        _require(edge["coordinates"] == path["coordinates"][index:index + 2], "path_geometry_does_not_match_native_edge_geometry")
    edge_sum = sum(by_edge[edge_id]["length_m"] for edge_id in edge_ids)
    geometry_sum = _geometry_length(path["coordinates"])
    _require(_same_length(edge_sum, expected) and _same_length(geometry_sum, expected), "path_edge_or_geometry_length_sum_mismatch")
    return {"passed": True, "path_exists": True, "NetworkX_length_m": expected,
            "saved_length_m": length, "edge_length_sum_m": edge_sum,
            "geometry_length_m": geometry_sum, "avoided_edge_intersections": []}


def verify_route_pair(graph, origin_node_id, target_node_id, affected_edge_ids,
                      route_result, require_baseline_affected=False):
    """Verify routes, preserving unreachable outcomes and parallel arcs.

    ``affected_edge_ids`` must exactly equal the route's declared directed-edge
    avoidance set. No way avoidance, endpoint snapping, road-state inference,
    or model calls occur. ``require_baseline_affected`` is an optional teacher
    admission gate: an ordinary connection cannot masquerade as a reroute.
    Invalid receipts and path inconsistencies raise ``ValueError``; a correctly
    reported unreachable route passes QA with ``conditional_path_exists=False``.
    NetworkX is imported lazily from the caller's configured local runtime.
    """
    _require(isinstance(graph, dict) and graph.get("version") == routing.VERSION,
             "matching_source_graph_required")
    _require(isinstance(graph.get("nodes"), dict) and isinstance(graph.get("edges"), list), "explicit_native_graph_nodes_and_edges_required")
    _require(type(require_baseline_affected) is bool, "explicit_boolean_reroute_admission_gate_required")
    origin = routing.identifier("node", origin_node_id)
    target = routing.identifier("node", target_node_id)
    _require(origin in graph["nodes"] and target in graph["nodes"], "route_endpoint_not_in_source_graph")
    _require(origin != target, "distinct_origin_and_destination_required_for_teacher_route")
    _require(isinstance(affected_edge_ids, (list, tuple, set, frozenset)) and
             all(isinstance(edge_id, str) and edge_id for edge_id in affected_edge_ids), "explicit_affected_directed_edge_ids_required")
    avoided = set(affected_edge_ids)
    by_edge = {}
    for edge in graph["edges"]:
        _require(isinstance(edge, dict) and isinstance(edge.get("edge_id"), str) and edge["edge_id"], "native_edge_identifier_required")
        _require(edge["edge_id"] not in by_edge, "unique_source_edge_ids_required")
        _require(edge.get("from") in graph["nodes"] and edge.get("to") in graph["nodes"], "source_edge_endpoint_not_in_graph")
        _require(isinstance(edge.get("way_id"), str) and edge["way_id"], "native_source_way_identifier_required")
        native_coordinates = [graph["nodes"][edge[key]]["coordinates"] for key in ("from", "to")]
        _require(edge.get("coordinates") == native_coordinates, "source_edge_geometry_must_match_its_two_native_nodes")
        length = _number(edge.get("length_m"), positive=True)
        _require(_same_length(length, _geometry_length(native_coordinates)), "source_edge_length_must_match_native_geometry")
        by_edge[edge["edge_id"]] = edge
    _require(avoided <= by_edge.keys(), "affected_edge_not_in_source_graph")
    _require(isinstance(route_result, dict) and route_result.get("version") == routing.VERSION,
             "matching_route_result_required")
    graph_sha = routing.digest(graph)
    _require(route_result.get("graph_sha256") == graph_sha, "route_result_graph_digest_mismatch")
    _require(route_result.get("origin") == origin and route_result.get("target") == target, "route_result_endpoint_mismatch")
    _require(route_result.get("avoided_way_ids") == [], "edge_only_model_avoidance_required_no_whole_way_closures")
    declared = route_result.get("avoided_edge_ids")
    _require(isinstance(declared, list) and all(isinstance(edge_id, str) for edge_id in declared) and
             len(declared) == len(set(declared)) and set(declared) == avoided, "route_avoidance_set_must_exactly_match_model_affected_edges")
    _require(route_result.get("source_refs") == graph.get("source_refs") and
             route_result.get("snapshot_time") == graph.get("snapshot_time"), "route_source_references_or_snapshot_mismatch")

    import networkx as nx

    baseline_graph, conditional_graph = nx.MultiDiGraph(), nx.MultiDiGraph()
    for value in (baseline_graph, conditional_graph):
        value.add_nodes_from(graph["nodes"])
    for edge in graph["edges"]:
        baseline_graph.add_edge(edge["from"], edge["to"], key=edge["edge_id"], weight=edge["length_m"])
        if edge["edge_id"] not in avoided:
            conditional_graph.add_edge(edge["from"], edge["to"], key=edge["edge_id"], weight=edge["length_m"])

    checks = {}
    for name, value in (("baseline", baseline_graph), ("conditional", conditional_graph)):
        distances = nx.single_source_dijkstra_path_length(value, origin, weight="weight")
        checks[name] = _check_path(route_result.get(name + "_route"), graph, by_edge,
                                   origin, target, distances.get(target), avoided if name == "conditional" else set())
    baseline_hits = [edge_id for edge_id in route_result["baseline_route"]["edge_ids"] if edge_id in avoided]
    _require(not require_baseline_affected or bool(baseline_hits), "baseline_does_not_cross_model_affected_edges_not_a_reroute_teacher")
    expected_change = None if any(not checks[name]["path_exists"] for name in checks) else checks["conditional"]["saved_length_m"] - checks["baseline"]["saved_length_m"]
    saved_change = route_result.get("length_change_m")
    _require(saved_change is None if expected_change is None else
             type(saved_change) in (int, float) and math.isfinite(saved_change) and _same_length(saved_change, expected_change),
             "route_length_change_mismatch")
    has_route = checks["conditional"]["path_exists"]
    effect = "no_conditional_path" if not has_route else "avoids_affected_baseline_edges" if baseline_hits else "ordinary_connection_baseline_already_avoids_affected_edges"
    return {"version": VERSION, "passed": True,
            "method": "NetworkX_directed_MultiDiGraph_shortest_distance_and_native_edge_geometry_checks",
            "NetworkX_version": nx.__version__, "graph_sha256": graph_sha,
            "route_sha256": routing.digest(route_result), "origin_node_id": origin, "target_node_id": target,
            "affected_edge_ids": sorted(avoided), "baseline": checks["baseline"], "conditional": checks["conditional"],
            "baseline_path_exists": checks["baseline"]["path_exists"], "conditional_path_exists": has_route,
            "baseline_affected_edge_ids": baseline_hits, "conditional_affected_edge_ids": [],
            "baseline_crosses_model_affected_edges": bool(baseline_hits), "reroute_effect": effect,
            "require_baseline_affected": require_baseline_affected, "length_change_m": expected_change,
            "length_absolute_tolerance_m": LENGTH_ABSOLUTE_TOLERANCE_M,
            "unknown_passability": True, "safe_or_cleared_route": False,
            "destination_connection_or_operation_certified_by_QA": False,
            "unreachable_is_real_world_isolation": False, "new_model_calls": 0, "network_calls": 0}
