"""Source-bound conditional candidate-footprint review-capacity references.

Reads prepared candidate-area evidence, region products, and the BRIGHT
native-affine asset registry.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import secrets

from mida import protocol_ids
from mida.agent.tool_schema import validate_call

VERSION = protocol_ids.INSPECTION_BUNDLE
READ = "evidence.read_area_ref"
PLAN = "planning.inspection_capacity"
TASK = "building_damage_assessment"
CASES = ("TRAIN99-0103", "TRAIN99-0108", "TRAIN99-0995", "TRAIN99-1007", "TRAIN99-1054")
SHA = re.compile(r"[0-9a-f]{64}\Z")
REF = re.compile(r"e201(?:area|plan)_[0-9a-f]{24}\Z")
ASSUMPTIONS = {
    "coverage_rate": {"value": 5000, "unit": "m2_per_team_working_day", "kind": "explicit_research_assumption_not_observed_rate",
        "statement": "Assume one review team covers5000m2 of selected candidate footprint per working-day capacity unit."},
    "available_teams": {"value": 4, "unit": "team", "kind": "explicit_research_assumption_not_observed_inventory",
        "statement": "Assume four available review teams; this is not measured staffing or deployment authority."},
    "deadline": {"value": 2, "unit": "working_day", "kind": "explicit_research_assumption_not_calendar_forecast",
        "statement": "Assume a two-working-day capacity target; travel, setup, weather and structural safety are not modelled."},
}


def require(condition, reason):
    if not condition: raise ValueError(reason)
def canonical(value): return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
def digest(value): return hashlib.sha256(canonical(value).encode()).hexdigest()
def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""): h.update(block)
    return h.hexdigest()
def pointer(value, path):
    if path == "": return value
    require(path.startswith("/"), "JSON_pointer_required")
    for key in path[1:].split("/"):
        key = key.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value
def escape(value): return value.replace("~", "~0").replace("/", "~1")


def schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False}}}


CATALOG = [schema(READ,
    "Read the bound public BRIGHT building-candidate footprint area after exact answer/product/native-affine checks. Metres derive only from the publisher-native metre CRS affine, never nominal GSD. This is a review footprint, not repair area, building entities, water area or confirmed damage.",
    {"case_id": {"type": "string", "pattern": "^TRAIN99-[0-9]{4}$"}}, ["case_id"]),
    schema(PLAN,
    "Compute conditional review-team capacity from the area receipt actually returned in this session and the frozen shared research assumptions. Return minimum teams, fixed-team duration and deadline shortfall. No caller numbers, actual staffing, field-feasibility or dispatch certification.",
    {"area_evidence_ref": {"type": "string", "pattern": "^e201area_[0-9a-f]{24}$"}}, ["area_evidence_ref"])]


def checked_sources(binding):
    """Re-read only the three explicitly bound metadata sources, no raw pixels."""
    for source in binding["source_files"].values():
        path = Path(source["path"])
        require(path.is_absolute() and SHA.fullmatch(source["sha256"]) and not path.is_symlink() and
                file_sha(path) == source["sha256"], "frozen_public_metadata_bytes_changed")
    source = binding["source_files"]["public_answer"]
    spec = binding["answer_row"]
    with Path(source["path"]).open("rb") as stream:
        offset, length = spec["offset_bytes"], spec["length_bytes"]
        require(type(offset) is int and offset >= 0 and type(length) is int and 0 < length <= 8 * 1024 * 1024, "bounded_public_answer_row_required")
        if offset:
            stream.seek(offset - 1); require(stream.read(1) == b"\n", "public_answer_JSONL_boundary_required")
        stream.seek(offset); row_bytes = stream.read(length)
    require(hashlib.sha256(row_bytes).hexdigest() == spec["slice_sha256"] and row_bytes.endswith(b"\n"), "selected_public_answer_slice_changed")
    answer = json.loads(row_bytes)
    region = json.loads(Path(binding["source_files"]["region_product"]["path"]).read_text())
    registry = json.loads(Path(binding["source_files"]["native_registry"]["path"]).read_text())
    record = pointer(registry, binding["native_registry_record_pointer"])
    require(digest(answer) == spec["record_sha256"] and answer["case_id"] == record["case_id"] == binding["case_id"] and
        answer["source"] == record["source"] == "BRIGHT" and answer["split"] == record["split"] == "TRAIN" and
        answer["task_id"] == TASK and answer["task_result"]["status"] == "model_estimate", "bound_original_positive_TRAIN_building_case_required")
    area = pointer(answer, binding["area_pointer"])
    require(area["unit"] == "m2" and area["basis"] == "native_projected_affine_model_area" and
        area["real_damage_or_registration_accuracy_certified"] is False and type(area["value"]) in (int, float) and
        math.isfinite(area["value"]) and area["value"] >= 0, "typed_native_metric_model_area_required_not_conditional_registration_or_water")
    receipt = pointer(answer, binding["region_receipt_pointer"])
    proof, metric = receipt["upstream_bound_proof"], region["metric_candidate_area"]
    require(receipt["state"] == "generated" and receipt["verified_by_separate_artifact_replay"] is True and
        receipt["case_id"] == proof["case_id"] == binding["case_id"] and receipt["task_id"] == proof["task_id"] == TASK and
        receipt["product_kind"] == "region_inventory" and receipt["sha256"] == binding["source_files"]["region_product"]["sha256"] and
        receipt["bytes"] == Path(receipt["path"]).stat().st_size and receipt["path"] == binding["source_files"]["region_product"]["path"] and
        proof["provenance_and_grid_replay_verified"] is True and proof["reference_record_sha256"] == answer["evidence_basis"]["record_sha256"] and
        proof["reference_finding_sha256"] == answer["evidence_basis"]["finding_sha256"], "verified_region_and_current_public_reference_binding_required")
    require(registry["eligible_record_count"] == len(registry["records"]) == 13 and registry["native_annotation_read"] is False and
        record["expected_tool"] == "seg.optical_sar_damage" and record["native_TIFF_header_verified"] is True and
        record["display_pixel_equivalence_verified"] is True and record["nominal_GSD_used"] is False and
        metric["kind"] == "publisher_native_CRS_affine_candidate_area" and metric["nominal_GSD_used"] is False and
        metric["registry_sha256"] == binding["source_files"]["native_registry"]["sha256"] and metric["registry_record_sha256"] == digest(record) and
        metric["grid"] == record["grid"] and region["shape_hw"] == record["native_shape_hw"] == proof["shape_hw"] and
        region["native_class_ids"] == [2, 3], "verified_publisher_native_affine_registry_and_model_classes_required")
    grid = record["grid"]
    epsg = int(str(grid["crs"]).removeprefix("EPSG:"))
    require(32601 <= epsg <= 32660 or 32701 <= epsg <= 32760 or 26901 <= epsg <= 26923, "known_metre_UTM_CRS_only")
    a, b, _, d, e, _ = grid["transform"]
    pixel_area = abs(a * e - b * d)
    require(type(region["candidate_pixels"]) is int and region["candidate_pixels"] >= 0 and
        math.isclose(pixel_area, record["pixel_area_m2"], rel_tol=1e-12) and
        math.isclose(region["candidate_pixels"] * pixel_area, area["value"], rel_tol=1e-10, abs_tol=1e-8) and
        math.isclose(metric["candidate_area_m2"], area["value"], rel_tol=1e-10, abs_tol=1e-8), "public_area_must_recompute_from_verified_native_affine_and_region_pixels")
    observations = proof["original_observation_binding"]
    require(set(observations) == {"PRE", "POST"} and proof["target_phase"] == "POST" and
        {phase: v["sha256"] for phase, v in observations.items()} == record["expected_display_input_sha256"] and
        all(v["shape_hw"] == record["native_shape_hw"] for v in observations.values()), "exact_original_PRE_POST_SHA_and_native_grid_required")
    return {"case_id": binding["case_id"], "source": "BRIGHT", "original_task_id": TASK,
        "candidate_footprint_area": {"value": area["value"], "unit": "m2", "basis": "publisher_native_affine_model_candidate_footprint",
            "review_coverage_definition": "adopt_this_candidate_footprint_as_conditional_review_workload_not_actual_repair_area"},
        "source_episode_id": record["source_episode_id"], "event_identity": deepcopy(binding["event_identity"]),
        "original_observation_binding": observations, "source_mask_sha256": proof["source_mask_sha256"],
        "native_grid": deepcopy(grid), "source_provenance": {"source_files": deepcopy(binding["source_files"]),
            "answer_row": deepcopy(spec), "area_pointer": binding["area_pointer"], "region_receipt_pointer": binding["region_receipt_pointer"],
            "native_registry_record_pointer": binding["native_registry_record_pointer"], "native_registry_record_sha256": digest(record),
            "region_metric_pointer": "/metric_candidate_area/candidate_area_m2", "current_reference": deepcopy(answer["evidence_basis"])},
        "physical_area_is_not_confirmed_damage_or_water": True, "independent_semantic_accuracy_certified": False}


def capacity(area_m2, assumptions):
    require(type(area_m2) in (int, float) and math.isfinite(area_m2) and area_m2 >= 0, "finite_nonnegative_candidate_m2_required")
    rate, teams, days = [assumptions[k]["value"] for k in ("coverage_rate", "available_teams", "deadline")]
    require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0 and type(teams) is int and teams >= 0 and
        type(days) in (int, float) and math.isfinite(days) and days > 0 and
        [assumptions[k]["unit"] for k in ("coverage_rate", "available_teams", "deadline")] ==
        ["m2_per_team_working_day", "team", "working_day"] and all(assumptions[k]["kind"].startswith("explicit_research_assumption") for k in assumptions),
        "typed_explicit_positive_capacity_assumptions_required")
    minimum = math.ceil(area_m2 / (rate * days))
    duration = area_m2 / (rate * teams) if teams else (0.0 if area_m2 == 0 else None)
    values = {
        "candidate_footprint_area": (area_m2, "m2", "returned_native_affine_model_candidate_area"),
        "coverage_rate": (rate, "m2_per_team_working_day", "explicit_research_assumption"),
        "available_teams": (teams, "team", "explicit_research_assumption"),
        "deadline": (days, "working_day", "explicit_research_assumption"),
        "workload_team_working_days": (area_m2 / rate, "team_working_day", "A/R"),
        "minimum_teams_for_deadline": (minimum, "team", "ceil(A/(R*D))"),
        "duration_with_available_teams": (duration, "working_day", "A/(R*N);null_if_N=0_and_A>0"),
        "minimum_full_working_days": (math.ceil(duration) if duration is not None else None, "working_day_block", "ceil(duration)"),
        "deadline_capacity": (rate * teams * days, "m2", "R*N*D"),
        "deadline_coverage_shortfall": (max(0, area_m2 - rate * teams * days), "m2", "max(0,A-R*N*D)"),
        "additional_teams_required": (max(0, minimum - teams), "team", "max(0,minimum_teams-N)"),
        "coverage_target_met_under_assumptions": (rate * teams * days >= area_m2, "boolean", "R*N*D>=A"),
    }
    return {key: {"value": value, "unit": unit, "formula_or_origin": formula} for key, (value, unit, formula) in values.items()}


class InspectionSession:
    def __init__(self, bundle, case_id):
        require(bundle["version"] == VERSION and case_id in bundle["records"] and bundle["assumptions"] == ASSUMPTIONS,
                "frozen_explicit_case_and_shared_research_assumptions_required")
        self.bundle, self.case_id = deepcopy(bundle), case_id
        self._bundle_sha = digest(bundle); self._nonce = secrets.token_hex(16)
        self.calls, self._returned, self._hashes = [], {}, {}
    def catalog(self): return deepcopy(CATALOG)
    def tools(self):
        return [{"name": c["function"]["name"], "description": c["function"]["description"], "inputSchema": c["function"]["parameters"]} for c in self.catalog()]
    def public_context(self):
        return {"case_id": self.case_id, "source": "BRIGHT", "original_positive_task_condition": TASK,
            "goal": "conditional_candidate_footprint_review_coverage_staffing_not_building_repair_or_water_drainage",
            "assumptions": deepcopy(ASSUMPTIONS), "event_identity": deepcopy(self.bundle["records"][self.case_id]["event_identity"]),
            "new_trigger_task_created": False, "A_output_observed": False}
    def _output(self, tool, data):
        result = {"status": "ok", "tool": tool, "version": VERSION, **deepcopy(data), "new_model_calls": 0,
            "new_detector_calls": 0, "native_annotation_read": False, "TEST_read": False, "training_admitted": False,
            "negative_evidence": False, "whole_mission_negative": None, "actual_dispatch_authorized": False,
            "structural_safety_certified": False, "independent_semantic_accuracy_certified": False}
        result["receipt_sha256_excluding_digest_and_evidence_ref"] = digest(result)
        prefix = "e201area_" if tool == READ else "e201plan_"
        result["evidence_ref"] = prefix + digest([self._nonce, tool, result])[:24]
        self._returned[result["evidence_ref"]], self._hashes[result["evidence_ref"]] = deepcopy(result), digest(result)
        return result
    def dispatch(self, name, arguments):
        require(len(self.calls) < 2, "two_tools_per_case_budget_exhausted_no_retry")
        args = deepcopy(arguments)
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else deepcopy(arguments)
            require(digest(self.bundle) == self._bundle_sha, "frozen_source_bundle_changed")
            validate_call(name, args, CATALOG)
            if name == READ:
                require(args["case_id"] == self.case_id and not self._returned, "read_only_current_case_once_before_planning")
                result = self._output(READ, checked_sources(self.bundle["records"][self.case_id]))
            elif name == PLAN:
                ref = args["area_evidence_ref"]
                require(ref in self._returned and self._returned[ref]["tool"] == READ and digest(self._returned[ref]) == self._hashes[ref], "area_ref_must_be_actual_unchanged_same_session_return")
                area = self._returned[ref]
                result = self._output(PLAN, {"case_id": self.case_id, "original_task_id": TASK,
                    "planning_scope": "conditional_candidate_footprint_review_coverage_only",
                    "source_area_evidence_ref": ref, "source_area_return_sha256": digest(area),
                    "assumptions": deepcopy(ASSUMPTIONS), "assumptions_sha256": digest(ASSUMPTIONS),
                    "quantities": capacity(area["candidate_footprint_area"]["value"], ASSUMPTIONS),
                    "worksite_feasibility_known": False, "working_day_is_capacity_unit_not_calendar_prediction": True})
            else: raise ValueError("unknown_planning_tool")
        except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as error:
            result = {"status": "error", "reason": "source_or_request_guard_failed:" + str(error), "negative_evidence": False,
                "whole_mission_negative": None, "new_model_calls": 0, "native_annotation_read": False, "TEST_read": False}
        self.calls.append({"sequence": len(self.calls) + 1, "tool": name, "arguments": args, "status": result["status"], "return_sha256": digest(result)})
        return deepcopy(result)


def checked_steps(steps):
    require(len(steps) == 2 and [s["tool"] for s in steps] == [READ, PLAN], "actual_two_step_source_to_capacity_history_required")
    area, plan = [s["result"] for s in steps]
    for value in (area, plan):
        payload = deepcopy(value)
        require(payload.pop("status") == "ok", "successful_actual_return_required")
        payload["status"] = "ok"; payload.pop("evidence_ref")
        sha = payload.pop("receipt_sha256_excluding_digest_and_evidence_ref")
        require(digest(payload) == sha, "actual_return_self_receipt_SHA_changed")
    require(steps[1]["arguments"] == {"area_evidence_ref": area["evidence_ref"]} and
        plan["source_area_evidence_ref"] == area["evidence_ref"] and plan["source_area_return_sha256"] == digest(area) and
        area["case_id"] == plan["case_id"] and plan["assumptions"] == ASSUMPTIONS and plan["assumptions_sha256"] == digest(ASSUMPTIONS) and
        plan["quantities"] == capacity(area["candidate_footprint_area"]["value"], ASSUMPTIONS), "causal_parent_SHA_assumptions_and_all_arithmetic_must_match")
    return area, plan


def normalize(value, steps):
    area, plan = checked_steps(steps)
    replacements = {area["evidence_ref"]: "ACTUAL_AREA_REF", plan["evidence_ref"]: "ACTUAL_PLAN_REF",
        digest(area): "ACTUAL_AREA_RETURN_SHA", digest(plan): "ACTUAL_PLAN_RETURN_SHA",
        area["receipt_sha256_excluding_digest_and_evidence_ref"]: "ACTUAL_AREA_SELF_SHA",
        plan["receipt_sha256_excluding_digest_and_evidence_ref"]: "ACTUAL_PLAN_SELF_SHA"}
    def walk(v):
        if isinstance(v, dict): return {k: walk(child) for k, child in v.items()}
        if isinstance(v, list): return [walk(child) for child in v]
        if isinstance(v, str):
            for source, target in replacements.items(): v = v.replace(source, target)
        return v
    return walk(value)
