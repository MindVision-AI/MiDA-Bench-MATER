"""Replay specialist observations and compute derived results within a scene.

The five T1/T2 tools read cached observations. Capacity, routing, comparison,
and chart tools compute their results from session-bound inputs.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import secrets
import xml.etree.ElementTree as ET

from mida import protocol_ids

VERSION = protocol_ids.EVIDENCE_RUNTIME
PROJECT = Path(__file__).resolve().parents[2]
CACHED_TOOLS = (
    "measure.task_assessment", "gis.model_candidate_intersection",
    "gis.prediction_population", "gis.model_candidate_native_terrain_relation",
    "gis.predicted_region_historical_context",
)
READ, CAPACITY = "mission.read_evidence", "planning.inspection_capacity"
CONTEXT, ROUTE = "planning.road_service_context", "planning.medical_access_candidates"
REPORTS, EVOLUTION, CHART = "evidence.delivered_reports", "analysis.impact_evolution", "vis.impact_timeline"
DETAIL = "evidence.read_detail"
_VERIFIED, _OFFSETS = {}, {}
_PRIVATE = {"gold", "labels", "annotations", "native_target", "private_audit",
            "private_native_target_not_runtime", "private_native_targets_not_runtime"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pointer(value, path):
    require(isinstance(path, str) and (path == "" or path.startswith("/")), "JSON_pointer_required")
    if path == "":
        return value
    for key in path.split("/")[1:]:
        key = key.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            require(key.isdigit() and (key == "0" or not key.startswith("0")), "canonical_array_index_required")
            value = value[int(key)]
        else:
            value = value[key]
    return value


def _escape(value):
    return str(value).replace("~", "~0").replace("/", "~1")


def _private(value):
    if isinstance(value, dict):
        if any(k in _PRIVATE for k in value):
            return True
        if (value.get("evaluator_private") is True or value.get("native_annotations_used") is True
                or value.get("gold_read") is True or value.get("native_annotation_read") is True):
            return True
        return any(_private(v) for v in value.values())
    return isinstance(value, list) and any(_private(v) for v in value)


def file_sha(path):
    path = Path(path)
    require(path.is_absolute() and path.is_file() and not path.is_symlink(), "regular_absolute_source_required")
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def verified_file(source):
    path = Path(source["path"])
    require(path.is_absolute() and path.is_file() and not path.is_symlink(), "regular_absolute_source_required")
    stat = path.stat()
    fingerprint = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    key = (str(path), source["sha256"])
    if _VERIFIED.get(key) != fingerprint:
        require(file_sha(path) == source["sha256"], "source_file_SHA_changed")
        _VERIFIED[key] = fingerprint
        _OFFSETS.pop(key, None)
    return path, key


def _source_record(ref):
    path, key = verified_file(ref)
    if "line_1based" in ref:
        number = ref["line_1based"]
        require(type(number) is int and number > 0, "one_based_source_row_required")
        if key not in _OFFSETS:
            offsets = []
            with path.open("rb") as stream:
                while True:
                    position = stream.tell()
                    if not stream.readline():
                        break
                    offsets.append(position)
            _OFFSETS[key] = offsets
        require(number <= len(_OFFSETS[key]), "source_row_out_of_range")
        with path.open("rb") as stream:
            stream.seek(_OFFSETS[key][number - 1])
            record = json.loads(stream.readline())
    else:
        record = json.loads(path.read_text(encoding="utf-8"))
        record = pointer(record, ref.get("json_pointer", ""))
    require(digest(record) == ref["record_sha256"], "source_record_SHA_changed")
    return record


def _public_ref(ref):
    result = {k: deepcopy(ref[k]) for k in ("sha256", "line_1based", "json_pointer", "obs_pointer", "record_sha256", "obs_sha256") if k in ref}
    result["source_id"] = "source_" + hashlib.sha256(ref["path"].encode()).hexdigest()[:20]
    return result


def compact_observation(tool, observation):
    """Fixed, target-independent bounded projection; raw values remain exact.

    Whole component inventories, 3x3 repetitions and population cell lists are
    not useful default context. Every omission is explicit with its raw JSON
    pointer/count. A caller can request details from its own returned source.
    This function accepts no Final, answer facts or desired prediction.
    """
    omitted = []
    skip = {"coverage_3x3", "touched_cells", "candidate_context_records", "facility_records_by_native_ID",
            "eligible_candidates", "hospital_candidates", "hospital_parcel_candidates", "source_provenance",
            "evidence_ref", "source_road_evidence_ref", "source_spatial_context_ref", "source_area_evidence_ref",
            "source_report_evidence_ref", "source_analysis_evidence_ref"}
    path_keys = {"path", "artifact_path", "artifact_ref", "region_product_ref", "binding_ref", "graph_ref",
                 "spatial_context_artifact_ref", "manifest_path", "declared_transport_path"}

    def walk(value, at=""):
        if isinstance(value, dict):
            result = {}
            for key, child in value.items():
                address = at + "/" + _escape(key)
                if key in skip or key in path_keys:
                    omitted.append({"pointer": address, "reason": "full_source_detail_not_default_context",
                                    "item_count": len(child) if isinstance(child, (list, dict)) else None})
                    continue
                result[key] = walk(child, address)
            return result
        if isinstance(value, list):
            limit = (16 if tool == DETAIL and at == "" else 1 if at.endswith("/top_components")
                     else 9 if at.endswith("/attempts") else 8)
            if len(value) > limit:
                omitted.append({"pointer": at, "reason": "explicit_first_items_projection",
                                "total_items": len(value), "returned_items": limit,
                                "next_offset": limit})
            return [walk(child, at + "/" + str(i)) for i, child in enumerate(value[:limit])]
        if isinstance(value, str) and value.startswith(("/Users/", "/root/", "/tmp/", "/mnt/", "/private/", "/var/", "/home/")):
            omitted.append({"pointer": at, "reason": "host_path_not_model_input"})
            return "host_artifact_path_withheld"
        return deepcopy(value)

    view = walk(observation)
    return {"result": view, "projection": {"policy": protocol_ids.PUBLIC_SOURCE_VIEW,
            "raw_observation_sha256": digest(observation), "omitted_fields": omitted,
            "complete_raw_available_by_same_session_detail": True,
            "value_rounding_or_zero_filling": False}}


def tool_catalog():
    def schema(name, description, properties, required=None):
        return {"name": name, "description": description, "inputSchema": {"type": "object",
            "properties": properties, "required": list(properties) if required is None else required,
            "additionalProperties": False}}
    string = {"type": "string", "minLength": 1}
    refs = {"type": "array", "items": string, "uniqueItems": True}
    result = [schema(name, "Verified cached_lookup of an actually recorded public " + name +
        " observation. No new detector or GIS execution. Use only this scene's asset and returned dependency refs.",
        {"case_id": string, "asset_id": string, "source_evidence_refs": refs}) for name in CACHED_TOOLS]
    result.extend([
        schema(READ, "Read verified cached specialist evidence; no preselected route or planning answer.", {"case_id": string}),
        schema(CAPACITY, "Execute candidate-area coverage arithmetic using the returned area and explicit standing resource assumptions.", {"area_evidence_ref": string}),
        schema(CONTEXT, "Read verified cached evidence-derived residential access and mapped hospital candidates; not a new perception call.", {"road_evidence_ref": string}),
        schema(ROUTE, "Execute and independently check all returned access/hospital candidate pairs on the frozen directed graph.", {"spatial_context_ref": string}),
        schema(REPORTS, "Read official reports delivered by the frozen cutoff; reports are observations, not hidden answers.", {"sequence_id": string}),
        schema(EVOLUTION, "Execute native-key/unit temporal arithmetic on the reports actually returned in this session.",
               {"report_evidence_ref": string, "native_path": {"type": "array", "items": string, "minItems": 3, "maxItems": 3}, "native_unit": string}),
        schema(CHART, "Render an SVG of the actual same-session native-unit temporal analysis.", {"analysis_evidence_ref": string}),
        schema(DETAIL, "Read a bounded page or scalar at an exact JSON pointer in this session's public source observation. Never reads private labels or teacher answers.",
               {"evidence_ref": string, "json_pointer": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 16}}),
    ])
    return result


def _validate(name, arguments):
    catalogs = {r["name"]: r["inputSchema"] for r in tool_catalog()}
    require(name in catalogs, "unknown_runtime_tool")
    schema = catalogs[name]
    require(isinstance(arguments, dict) and set(arguments) == set(schema["required"]), "exact_tool_arguments_required")
    for key, value in arguments.items():
        kind = schema["properties"][key]["type"]
        require((kind == "string" and isinstance(value, str) and (value or key == "json_pointer")) or
                (kind == "integer" and type(value) is int) or (kind == "array" and isinstance(value, list)), "typed_tool_argument_required")
        if kind == "array":
            require(all(isinstance(v, str) and v for v in value), "string_array_argument_required")
            if key == "source_evidence_refs":
                require(len(value) == len(set(value)), "unique_source_refs_required")
        if key == "native_path":
            require(len(value) == 3, "three_native_keys_required")
    if name == DETAIL:
        require(arguments["offset"] >= 0 and 1 <= arguments["limit"] <= 16, "bounded_detail_page_required")


class UnifiedSession:
    """Trusted frozen per-scene config, untrusted model calls, fresh output dir.

    An asset's source_ref comes from the prepared evidence step or a standalone
    tool return with an empty obs_pointer. The MCP launcher verifies the
    scene configuration checksum.
    """
    def __init__(self, config, output_dir=None):
        require(isinstance(config, dict) and config.get("version") == VERSION and not _private(config), "public_evidence_config_required")
        self.config = deepcopy(config)
        self._config_sha = digest(config)
        self.case_id = config["case_id"]
        require(isinstance(self.case_id, str) and self.case_id and not self.case_id.startswith("TEST"), "TRAIN_scene_scope_required")
        self.assets = {}
        for asset in config.get("assets", []):
            identifier = asset["asset_id"]
            require(identifier not in self.assets and asset["tool"] in {t["name"] for t in tool_catalog()} - {DETAIL}, "unique_registered_asset_required")
            require(asset.get("case_binding", {}).get("case_id") == self.case_id, "asset_case_scope_required")
            require(asset.get("runtime_visible", True) is True and asset.get("evidence_lane") != "private_native_annotation_target", "private_reference_asset_forbidden")
            self.assets[identifier] = deepcopy(asset)
        for asset in self.assets.values():
            require(set(asset.get("depends_on", [])) <= set(self.assets) and asset["asset_id"] not in asset.get("depends_on", []), "bound_dependency_assets_required")
        self.output = Path(output_dir).resolve() if output_dir is not None else None
        if self.output is not None:
            require(not self.output.exists(), "fresh_runtime_output_required")
            self.output.mkdir(parents=True)
        self.nonce = secrets.token_hex(16)
        self.returned, self.raw, self.completed, self.journal = {}, {}, {}, []
        self._used = set()

    def tools(self):
        return deepcopy(tool_catalog())

    def public_inventory(self):
        return [{k: deepcopy(asset[k]) for k in ("asset_id", "tool", "task_id", "depends_on") if k in asset}
                for asset in self.assets.values()]

    def _bound(self, reference, tools=None):
        require(reference in self.returned, "same_session_returned_evidence_ref_required")
        value = self.returned[reference]
        require(digest(value["response"]) == value["sha256"], "returned_evidence_mutated")
        require(tools is None or value["response"]["tool"] in tools, "evidence_tool_dependency_mismatch")
        return value

    def _asset(self, name, args):
        if name in CACHED_TOOLS:
            require(args["case_id"] == self.case_id, "cross_scene_call_forbidden")
            require(args["asset_id"] in self.assets, "bound_asset_not_available")
            asset = self.assets[args["asset_id"]]
            require(asset["tool"] == name, "asset_tool_mismatch")
        else:
            candidates = [a for a in self.assets.values() if a["tool"] == name]
            require(len(candidates) == 1, "one_compatible_bound_asset_required")
            asset = candidates[0]
            if name == READ:
                require(args["case_id"] == self.case_id, "cross_scene_call_forbidden")
            if name == REPORTS:
                require(args["sequence_id"] == self.case_id, "cross_sequence_call_forbidden")
        deps = asset.get("depends_on", [])
        require(all(identifier in self.completed for identifier in deps), "required_source_tool_not_returned")
        references = [self.completed[identifier] for identifier in deps]
        for reference in references:
            self._bound(reference)
        if name in CACHED_TOOLS:
            require(args["source_evidence_refs"] == references, "exact_same_session_dependency_refs_required")
        require(asset["asset_id"] not in self._used, "bound_asset_once_only_no_silent_retry")
        return asset, references

    def arguments_for_asset(self, asset_id):
        asset = self.assets[asset_id]
        name = asset["tool"]
        deps = [self.completed[identifier] for identifier in asset.get("depends_on", [])]
        if name in CACHED_TOOLS:
            return {"case_id": self.case_id, "asset_id": asset_id, "source_evidence_refs": deps}
        if name == READ:
            return {"case_id": self.case_id}
        if name == REPORTS:
            return {"sequence_id": self.case_id}
        require(len(deps) == 1, "one_primary_dependency_required")
        if name == CAPACITY:
            return {"area_evidence_ref": deps[0]}
        if name == CONTEXT:
            return {"road_evidence_ref": deps[0]}
        if name == ROUTE:
            return {"spatial_context_ref": deps[0]}
        if name == EVOLUTION:
            return {"report_evidence_ref": deps[0], **deepcopy(self.returned[deps[0]]["response"]["result"]["focus"])}
        if name == CHART:
            return {"analysis_evidence_ref": deps[0]}
        raise ValueError("unknown_asset_arguments")

    def _load(self, asset):
        record = _source_record(asset["source_ref"])
        require(not _private(record), "private_native_reference_source_forbidden")
        require(not str(record.get("tool", "")).startswith("reference."), "private_reference_tool_forbidden")
        require(record.get("tool") == asset["tool"], "recorded_public_tool_name_mismatch")
        source = asset["source_ref"]
        observation = pointer(record, source.get("obs_pointer", ""))
        require(isinstance(observation, dict) and digest(observation) == source["obs_sha256"], "recorded_public_observation_SHA_changed")
        require(observation.get("status") not in {"error", "unavailable"}, "source_observation_not_successful")
        raw_args = pointer(record, source["args_pointer"]) if "args_pointer" in source else {}
        declared_case = record.get("case_id", raw_args.get("case_id"))
        require(declared_case is None or declared_case == self.case_id, "source_record_cross_scene_forbidden")
        return deepcopy(observation)

    def _finish(self, asset, name, raw, refs, kind, extra_sources=None):
        projection = compact_observation(name, raw)
        response = {"version": VERSION, "status": "ok", "tool": name, "case_id": self.case_id,
            "execution_kind": kind, "cached_lookup": kind == "cached_lookup", "new_model_calls": 0,
            "new_detector_calls": 0, "source_evidence_refs": list(refs),
            "source_refs": [{**_public_ref(asset["source_ref"]), "source_role":
                "cached_public_observation" if kind == "cached_lookup" else "prior_operation_provenance_not_new_result"}]
                + (extra_sources or []), **projection}
        response["evidence_ref"] = "e225_" + digest([self.nonce, asset["asset_id"], response])[:24]
        reference = response["evidence_ref"]
        self.returned[reference] = {"response": deepcopy(response), "sha256": digest(response), "asset_id": asset["asset_id"]}
        self.raw[reference] = deepcopy(raw)
        self.completed[asset["asset_id"]] = reference
        return response

    def _dependencies(self, args, key, expected):
        parent = self._bound(args[key], expected)
        return args[key], deepcopy(self.raw[args[key]]), parent

    def _route(self, context):
        from mida.tools import routing as routing
        from mida.tools.route_candidates import verify_route_pair
        require(self.output is not None, "fresh_output_required_for_route_artifacts")
        sources = self.config["route_sources"]
        graph_path, _ = verified_file(sources["graph"])
        binding_path, _ = verified_file(sources["binding"])
        graph, binding = json.loads(graph_path.read_text()), json.loads(binding_path.read_text())
        origins, targets = context["access"]["selected_origins"], context["hospitals"]["selected_targets"]
        require(0 < len(origins) <= 3 and 0 < len(targets) <= 3 and context.get("selection_uses_route_outcomes") is False, "finite_preselected_evidence_candidates_required")
        require(context.get("graph_sha256") == digest(graph) and context.get("binding_sha256") == sources["binding"]["sha256"], "candidate_context_graph_binding_changed")
        edges = {e["edge_id"]: e for e in graph["edges"]}
        attempts = []
        for origin in origins:
            for target in targets:
                result = routing.route(graph, origin["node_id"], target["access_node_id"], avoid_edge_ids=binding["planning_avoid_edge_ids"])
                qa = verify_route_pair(graph, origin["node_id"], target["access_node_id"], binding["planning_avoid_edge_ids"], result)
                require(qa["passed"], "route_independent_QA_failed")
                artifact = {"origin": origin, "target": target, "route": result, "QA": qa,
                    "route_road_names": list(dict.fromkeys(edges[e]["source_tags"].get("name", edges[e]["way_id"]) for e in result["conditional_route"]["edge_ids"]))}
                name = "route_" + digest([origin["node_id"], target["access_node_id"]])[:20] + ".json"
                path = self.output / name
                with path.open("x", encoding="utf-8") as stream:
                    stream.write(canonical(artifact) + "\n")
                attempts.append({"origin_node_id": origin["node_id"], "target_node_id": target["access_node_id"],
                    "hospital_name": target["hospital_name"], "baseline_length_m": result["baseline_route"]["length_m"],
                    "conditional_length_m": result["conditional_route"]["length_m"], "length_change_m": result["length_change_m"],
                    "baseline_hit_road_names": sorted({edges[e]["source_tags"].get("name", edges[e]["way_id"]) for e in qa["baseline_affected_edge_ids"]}),
                    "route_road_names": artifact["route_road_names"], "reroute_effect": qa["reroute_effect"], "QA_passed": True,
                    "artifact_id": name, "artifact_sha256": file_sha(path)})
        feasible = sorted((a for a in attempts if a["conditional_length_m"] is not None),
                          key=lambda a: (a["conditional_length_m"], a["origin_node_id"], a["target_node_id"]))
        return {"attempts": attempts, "recommended": feasible[0] if feasible else None, "length_unit": "m",
                "all_candidate_pairs_evaluated": True, "no_candidates_added_after_route_outcomes": True}

    def _execute(self, asset, name, args, refs):
        from mida.tools.report_analysis import analyze_prefix, chart_svg
        if name in CACHED_TOOLS or name in {READ, CONTEXT, REPORTS}:
            raw = self._load(asset)
            if name == CONTEXT:
                reference, _, _ = self._dependencies(args, "road_evidence_ref", {READ})
                require(refs == [reference], "bound_primary_dependency_required")
            if name == REPORTS:
                from mida.tools.report_series import select_focus
                focus = select_focus(raw["reports"])
                raw["focus"] = {"native_path": focus["native_path"], "native_unit": focus["native_unit"]}
            return self._finish(asset, name, raw, refs, "cached_lookup")
        # Calculation-source artifacts are provenance, not answers to copy.
        # Verify that these admitted operation records still exist unchanged,
        # then independently execute the CPU operation below.
        self._load(asset)
        if name == CAPACITY:
            from mida.tools.inspection import ASSUMPTIONS, capacity
            reference, source, _ = self._dependencies(args, "area_evidence_ref", {READ})
            require(refs == [reference], "bound_primary_dependency_required")
            area = source.get("area_result", source)
            if "standing_resource_policy" in self.config:
                require(self.config["standing_resource_policy"] == ASSUMPTIONS, "standing_resource_policy_changed")
            quantity = area["candidate_footprint_area"]
            require(quantity["unit"] == "m2" and quantity["basis"] == "publisher_native_affine_model_candidate_footprint", "native_metric_model_candidate_area_required")
            raw = {"source_area_evidence_ref": reference, "assumptions": deepcopy(ASSUMPTIONS),
                   "quantities": capacity(quantity["value"], ASSUMPTIONS), "worksite_feasibility_known": False}
            return self._finish(asset, name, raw, refs, "local_calculation")
        if name == ROUTE:
            reference, source, _ = self._dependencies(args, "spatial_context_ref", {CONTEXT})
            require(refs == [reference], "bound_primary_dependency_required")
            raw = self._route(source)
            raw["source_spatial_context_ref"] = reference
            extra = [{"source_id": "route_" + key, "sha256": value["sha256"]} for key, value in self.config["route_sources"].items()]
            return self._finish(asset, name, raw, refs, "local_calculation", extra)
        if name == EVOLUTION:
            from mida.tools.report_series import select_focus, summarize, FOCUS_PATHS
            reference, source, _ = self._dependencies(args, "report_evidence_ref", {REPORTS})
            require(refs == [reference], "bound_primary_dependency_required")
            focus = select_focus(source["reports"])
            require(args["native_path"] == focus["native_path"] and args["native_unit"] == focus["native_unit"], "returned_exact_native_focus_required")
            analysis = analyze_prefix(source["reports"], source["evidence_cutoff"])
            # Retain the full actual calculation internally, export only the
            # fixed focus and local-road context, not the huge pairwise matrix.
            series = [s for s in analysis["series"] if s["native_path"] in [focus["native_path"], list(FOCUS_PATHS[1])]]
            raw = {"analysis": {k: deepcopy(v) for k, v in analysis.items() if k not in {"series", "adjacent_comparisons"}},
                   "focus": {"native_path": focus["native_path"], "native_unit": focus["native_unit"]},
                   "summary": summarize(analysis, focus), "series": series,
                   "source_report_evidence_ref": reference, "all_reports_available_before_task_decision": True,
                   "future_reports_used": False}
            raw["analysis"]["series"] = series
            return self._finish(asset, name, raw, refs, "local_calculation")
        if name == CHART:
            reference, source, _ = self._dependencies(args, "analysis_evidence_ref", {EVOLUTION})
            require(refs == [reference] and self.output is not None, "bound_analysis_and_fresh_chart_output_required")
            svg = chart_svg(source["analysis"], {"status": "SUPPORTED", **source["focus"]})
            ET.fromstring(svg)
            path = self.output / "impact_timeline.svg"
            with path.open("x", encoding="utf-8") as stream:
                stream.write(svg)
            return self._finish(asset, name, {"artifact_id": path.name, "artifact_type": "image/svg+xml",
                "artifact_sha256": file_sha(path), "source_analysis_evidence_ref": reference}, refs, "local_render")
        raise ValueError("unknown_execution_branch")

    def _detail(self, args):
        parent = self._bound(args["evidence_ref"])
        value = pointer(self.raw[args["evidence_ref"]], args["json_pointer"])
        require(not _private(value), "private_detail_forbidden")
        total = len(value) if isinstance(value, list) else None
        require(isinstance(value, list) or args["offset"] == 0, "offset_only_for_arrays")
        selected = value[args["offset"]:args["offset"] + args["limit"]] if isinstance(value, list) else value
        projected = compact_observation(DETAIL, selected)
        require(len(canonical(projected).encode()) <= 24000, "detail_too_large_use_more_specific_pointer")
        response = {"version": VERSION, "status": "ok", "tool": DETAIL, "case_id": self.case_id,
            "execution_kind": "cached_lookup", "cached_lookup": True, "source_evidence_refs": [args["evidence_ref"]],
            "source_refs": deepcopy(parent["response"]["source_refs"]), "json_pointer": args["json_pointer"],
            "offset": args["offset"], "total_items": total, "returned_items": len(selected) if total is not None else None,
            "next_offset": args["offset"] + len(selected) if total is not None and args["offset"] + len(selected) < total else None,
            "new_model_calls": 0, "new_detector_calls": 0, **projected}
        reference = "e225_" + digest([self.nonce, DETAIL, args, response])[:24]
        response["evidence_ref"] = reference
        self.returned[reference] = {"response": deepcopy(response), "sha256": digest(response), "asset_id": None}
        self.raw[reference] = deepcopy(selected)
        return response

    def dispatch(self, name, arguments):
        asset = None
        try:
            require(digest(self.config) == self._config_sha, "frozen_runtime_config_changed")
            _validate(name, arguments)
            if name == DETAIL:
                response = self._detail(arguments)
            else:
                asset, refs = self._asset(name, arguments)
                self._used.add(asset["asset_id"])
                response = self._execute(asset, name, arguments, refs)
        except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError) as error:
            # Fail closed, do not return old success, repeat a model call or
            # turn missing evidence into a negative. The private journal keeps
            # the exception; the model sees no filesystem path/token dump.
            response = {"version": VERSION, "status": "unavailable", "tool": name,
                "case_id": self.case_id, "reason": str(error) if isinstance(error, ValueError) else type(error).__name__,
                "execution_kind": "not_executed", "whole_mission_negative": None,
                "new_model_calls": 0, "new_detector_calls": 0}
        entry = {"sequence": len(self.journal) + 1, "tool": name, "arguments": deepcopy(arguments),
                 "asset_id": asset["asset_id"] if asset else None, "response": deepcopy(response), "response_sha256": digest(response)}
        self.journal.append(entry)
        if self.output is not None:
            with (self.output / "CALLS.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(canonical(entry) + "\n")
        return deepcopy(response)
