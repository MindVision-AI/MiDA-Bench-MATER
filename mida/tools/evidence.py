"""Readable evidence preserving the field paths seen by the trained policy.

Only redundant context is trimmed. Retained values keep their native JSON path,
type and unit. One short semantic note replaces duplicated fact overlays.
"""
from copy import deepcopy
import math

from mida import protocol_ids
from mida.tools.runtime import CACHED_TOOLS, READ, CAPACITY, CONTEXT, ROUTE, REPORTS, EVOLUTION, CHART, DETAIL

VERSION=protocol_ids.NATIVE_FIELDS
NOTES = {
    CACHED_TOOLS[0]: 'Areas are in m². fraction_of_grid uses the whole image as its denominator; fraction_of_selected uses all selected candidates. Connected components are not buildings. Queried building/road counts cover only the supplied geometry. Centerline overlap does not establish full-width blockage. Current water is not necessarily abnormal flooding.',
    CACHED_TOOLS[2]: 'weighted_residential_spatial_proxy is the overlap-weighted population proxy for damage candidates; whole_touched_cell_residential_proxy sums whole touched population cells; touched_valid_cell_count counts grid cells. Do not confuse these with confirmed people, distances, or percentages. population_epoch gives the population year. The scope is the damage candidates, not the whole image.',
    CACHED_TOOLS[3]: 'Within each channel, compare only fraction_of_candidate_in_high_region (high-value share of candidates) with fraction_of_background_in_high_region (high-value share of background). Both are fractions from 0 to 1. Native elevation/slope physical units are not certified.',
    CACHED_TOOLS[4]: 'Road lengths are in metres and describe surrounding mapped roads, not affected roads. The 100 and 500 entries in buffers_m have their own radii. in_image includes only image coverage; whole_buffer includes areas outside it. nearest_within1000m always gives straight-line distance within a 1000-metre search window; do not conflate it with 500-metre road statistics. null and no_mapped_record mean no record was retrieved. See snapshot_time for the timestamp.',
    READ: 'candidate_footprint_area is the candidate inspection footprint in square metres; candidate_pixels is a pixel count. Use the returned centroid_region_3x3 for component centroid location.',
    CAPACITY: 'quantities are calculated under the supplied team, productivity and deadline assumptions. duration_with_available_teams is a continuous capacity duration; minimum_full_working_days is the rounded-up count of full working-day blocks. They are different quantities.',
    CONTEXT: 'Origins are road-network access points near model-affected roads. All distance fields here are geometric distances; obtain route lengths from the route tool.',
    ROUTE: 'Lengths are in metres. reroute_effect states whether the route actually avoids affected segments of the original route. When length_change_m is 0, do not invent an additional detour.',
    REPORTS: "Each report's consequences belong to its acquisition_time; delivery_time is the delivery timestamp.",
    EVOLUTION: 'summary describes changes in the quantity specified by focus. Each series retains its native_path, unit and per-observation times. Its last value belongs only to the last observation, not the entire time series.',
}


MISSING = object()
ZONES = [
    ['upper-left', 'upper-center', 'upper-right'],
    ['middle-left', 'center', 'middle-right'],
    ['lower-left', 'lower-center', 'lower-right'],
]


def pointer(tree, path, default=MISSING):
    try:
        for part in path.split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            tree = tree[int(part)] if isinstance(tree, list) else tree[part]
        return tree
    except (KeyError, IndexError, TypeError, ValueError):
        return default


def position(centroid, shape, bbox=None):
    if not isinstance(shape, (list,tuple)) or len(shape)!=2 or not isinstance(centroid, (list,tuple)) or len(centroid)!=2:
        return None
    h,w = shape; x,y = centroid
    vals = [h,w,x,y]
    if not all(type(v) in (int,float) and math.isfinite(v) for v in vals) or h<=0 or w<=0 or not (0<=x<w and 0<=y<h):
        return None
    out = {'centroid_zone_3x3': ZONES[int(3*y/h)][int(3*x/w)],
           'coordinate_frame':'image pixels; x right, y down',
           'rule':'row=floor(3*y/H), column=floor(3*x/W); centroid is not entire component extent'}
    if isinstance(bbox,(list,tuple)) and len(bbox)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in bbox):
        x0,y0,x1,y1=bbox
        if 0<=x0<x1<=w and 0<=y0<y1<=h:
            # Half-open bbox: endpoint exactly at a cell boundary does not add the next cell.
            cols = range(int(3*x0/w), min(2,int(3*math.nextafter(x1,-math.inf)/w))+1)
            rows = range(int(3*y0/h), min(2,int(3*math.nextafter(y1,-math.inf)/h))+1)
            out['bbox_overlaps_zones_3x3'] = [ZONES[r][c] for r in rows for c in cols]
            out['bbox_scope'] = 'bounding rectangle coverage, not positive-mask occupancy'
    return out


REGIONS = {
    'upper_left': 'upper-left', 'upper_center': 'upper-center', 'upper_middle': 'upper-center',
    'upper_right': 'upper-right', 'middle_left': 'middle-left', 'middle_center': 'center',
    'middle_middle': 'center', 'middle_right': 'middle-right', 'lower_left': 'lower-left',
    'lower_center': 'lower-center', 'lower_middle': 'lower-center', 'lower_right': 'lower-right',
}


def native_view(wire):
    out={k:deepcopy(v) for k,v in wire.items() if k!='evidence_guide'}
    g=wire.get('evidence_guide',{});d=wire.get('result');name=wire.get('tool')
    out['evidence_presentation']={'version':VERSION,'mode':'native_fields',
        'task_scope':deepcopy(g.get('task_scope',{})),
        'full_result_readable_via':DETAIL,'source_evidence_ref':wire.get('evidence_ref')}
    if not isinstance(d,dict) or not g.get('status',{}).get('measurement_available'):
        out['evidence_presentation']['mode']='original_payload'
        return out
    r=deepcopy(d)
    def loc(body,center_key,shape,bbox_key):
        p=position(body.get(center_key),shape,body.get(bbox_key))
        if p:
            body['centroid_region_3x3']=p['centroid_zone_3x3']
            body['bbox_overlaps_regions_3x3']=p.get('bbox_overlaps_zones_3x3',[])
    if name==CACHED_TOOLS[0]:
        for block in ('task','current_water','same_index_gain_water'):
            obj=r.get(block)
            if not isinstance(obj,dict):continue
            for c in obj.get('selected',{}).get('regions',{}).get('top_components',[]):
                loc(c,'centroid_pixel_index_xy',obj.get('grid',{}).get('shape_hw'),'bbox_xyxy_exclusive')
        for e in r.get('entities',[]):
            if isinstance(e.get('relative_region'),str):e['relative_region_zh']=REGIONS.get(e['relative_region'],e['relative_region'])
        # Full original model-return/probability audits stay readable by pointer.
        r.pop('original_model_evidence',None)
    elif name==CACHED_TOOLS[2]:
        keys=['status','weighted_residential_spatial_proxy','whole_touched_cell_residential_proxy',
              'touched_cell_count','touched_valid_cell_count','population_epoch','role',
              'native_population_coverage_complete','invalid_population_overlap_fraction',
              'actual_affected_people_known','actual_evacuation_demand_known']
        r={k:r[k] for k in keys if k in r}
    elif name==CACHED_TOOLS[3]:
        r={k:r[k] for k in ['status','candidate_pixels','background_pixels','scene_pixels',
                            'physical_units_certified','causal_or_future_risk_inference'] if k in r}
        r['channels']={c:{'upper_quartile':{k:deepcopy(v) for k,v in x.get('upper_quartile',{}).items()
                          if k in ['fraction_of_candidate_in_high_region','fraction_of_background_in_high_region']}}
                       for c,x in d.get('channels',{}).items()}
    elif name==CACHED_TOOLS[4]:
        for clip,body in r.get('scopes',{}).items():
            if clip not in {'in_image','whole_buffer'}:continue
            scope = 'image-covered portion' if clip == 'in_image' else 'whole buffer, including outside the image'
            for radius,buf in body.get('buffers_m',{}).items():
                buf.pop('facility_native_IDs',None)
                buf['scope_label'] = f'{radius} m buffer; {scope}'
            for near in body.get('nearest_within1000m',{}).values():
                near['nearest_mapped_records']=[{k:deepcopy(x[k]) for k in ['name','source_id','geometry_type'] if k in x}
                                                 for x in near.get('nearest_mapped_records',[])]
    elif name==READ:
        area=r.get('area_result')
        if isinstance(area,dict):
            r['area_result']={k:area[k] for k in ['status','case_id','original_task_id','candidate_footprint_area','physical_area_is_not_confirmed_damage_or_water'] if k in area}
        region=r.get('region_summary',{})
        for c in region.get('largest_five_returned_components',[]):
            loc(c,'centroid_pixel_index_xy',region.get('shape_hw'),'bbox_xyxy_exclusive')
    elif name==CAPACITY:
        pass
    elif name==CONTEXT:
        r={'status':d.get('status'),'case_id':d.get('case_id'),
           'access':{'selected_origins':[{k:deepcopy(x[k]) for k in ['node_id','coordinates','source_affected_road_name','distance_to_stable_impact_m'] if k in x}
                                       for x in d.get('access',{}).get('selected_origins',[])]},
           'hospitals':{'selected_targets':[{k:deepcopy(x[k]) for k in ['access_node_id','hospital_name','hospital_way_id','distance_from_reference_to_campus_geometry_m'] if k in x}
                                           for x in d.get('hospitals',{}).get('selected_targets',[])]}}
    elif name==REPORTS:
        r={k:r[k] for k in ['sequence_id','report_count','evidence_cutoff','focus','status'] if k in r}
        r['reports']=[{k:deepcopy(x[k]) for k in ['product_id','acquisition_time','delivery_time','consequences'] if k in x}
                      for x in d.get('reports',[])]
    elif name==EVOLUTION:
        r.pop('analysis',None)
    elif name==DETAIL:
        out['evidence_presentation']['detail_field_semantics']=[{k:deepcopy(f[k]) for k in ['meaning','unit','state'] if k in f} for f in g.get('key_facts',[])]
    out['result']=r
    if name in NOTES:out['evidence_semantics']=NOTES[name]
    return out


TASKS = {
    "building_damage_assessment": "predicted building-damage footprint",
    "landslide_extent_assessment": "current landslide candidate footprint",
    "landslide_change_assessment": "PRE/POST landslide-related change footprint",
    "flood_extent_assessment": "predicted water / water-change footprint (see each field scope)",
    "road_impact_assessment": "predicted road surface impact footprint",
    "road_blockage_assessment": "local road obstruction candidate footprint",
}


MEANINGS = {
    CACHED_TOOLS[0]: "Task-specific model measurements; retain the declared mask or queried-entity scope.",
    CACHED_TOOLS[1]: "Spatial intersection of explicitly named candidate layers; preserve both input scopes.",
    CACHED_TOOLS[2]: "Residential population raster overlap with the source predicted footprint.",
    CACHED_TOOLS[3]: "Candidate versus background terrain distribution on the native scene grid.",
    CACHED_TOOLS[4]: "Historical mapped context around the source predicted footprint.",
    READ: "Specialist candidate evidence; the candidate footprint can define a conditional review workload.",
    CAPACITY: "Inspection coverage arithmetic under the explicitly supplied resource assumptions.",
    CONTEXT: "Evidence-derived network access junctions and mapped hospital candidates.",
    ROUTE: "Conditional paths computed on the frozen directed road graph, avoiding specified edges.",
    REPORTS: "Official observations delivered no later than the evidence cutoff.",
    EVOLUTION: "Changes between delivered observations of the same native quantity and unit.",
    CHART: "A visualization artifact of returned analysis; no additional measurement.",
    DETAIL: "A page or scalar from one earlier public observation, not a new detector result.",
}


SUCCESS = {"ok", "supported_spatial_proxy", "success", "available"}


def task_binding(response, asset=None, parents=()):
    """Resolve a declared operation and its subjects, retaining contradictions."""
    result = response.get("result")
    result = result if isinstance(result, dict) else {}
    operation = (asset or {}).get("task_id")
    declarations = []
    if operation in TASKS:
        declarations.append(("public_asset.task_id", operation))
    for path in ("/task_id", "/measurement_scope/task_id", "/original_task_id", "/area_result/original_task_id"):
        value = pointer(result, path, None)
        if isinstance(value, str) and value in TASKS:
            declarations.append(("result" + path, value))
    kind = result.get("kind")
    if isinstance(kind, str) and kind in {"building_damage_candidates", "road_impact_candidates"}:
        declarations.append(("result/kind", "building_damage_assessment" if kind.startswith("building") else "road_impact_assessment"))
    direct = sorted({v for _, v in declarations})
    inherited = sorted({t for p in parents for t in p.get("task_scope", {}).get("subject_tasks", [])})
    conflict = len(direct) > 1 or (direct and inherited and not set(direct).issubset(inherited))
    if any(p.get("task_scope", {}).get("binding_status") == "conflict" for p in parents):
        conflict = True
    subjects = sorted(set(direct or inherited))
    return {"operation": operation or response.get("tool"), "subject_tasks": subjects,
            "binding_status": "conflict" if conflict else "bound" if subjects else "not_declared",
            "basis": [s for s, _ in declarations] or (["same_session_source_evidence"] if inherited else [])}


def evidence_guide(response, asset=None, parents=()):
    tool = response.get("tool")
    result = response.get("result")
    data = result if isinstance(result, dict) else {}
    binding = task_binding(response, asset, parents)
    observation_status = data.get("status", "not_separately_declared")
    usable = response.get("status") == "ok" and (
        observation_status in SUCCESS or observation_status == "not_separately_declared")
    if binding["binding_status"] == "conflict":
        usable = False
    guide = {
        "version": protocol_ids.TASK_SCOPE, "task_scope": binding,
        "status": {"execution": response.get("status"), "observation": observation_status,
                   "measurement_available": usable},
        "meaning": MEANINGS.get(tool, "Unrecognized tool; no semantic certification."),
        "pointer_base": "result", "key_facts": [], "field_rules": [], "notes": [],
    }
    facts, rules, notes = guide["key_facts"], guide["field_rules"], guide["notes"]

    def fact(path, meaning, unit, denominator=None, state=None):
        value = pointer(result, path)
        if value is MISSING:
            return
        if not usable:
            resolved = "not_computed_or_unusable"
        elif denominator and denominator.get("value", MISSING) == 0:
            resolved = "undefined_empty_denominator"
        elif value is None:
            resolved = state or "unknown_not_zero"
        else:
            resolved = state or ("measured_zero" if type(value) in (int, float) and value == 0 else "available")
        item = {"pointer": path, "meaning": meaning, "value": deepcopy(value), "unit": unit, "state": resolved}
        if denominator:
            item["denominator"] = deepcopy(denominator)
        facts.append(item)

    def denominator(path, meaning):
        value = pointer(result, path)
        return {"pointer": path, "meaning": meaning, "value": None if value is MISSING else value}

    def rule(pattern, meaning, unit):
        rules.append({"pattern": pattern, "meaning": meaning, "unit": unit})

    if tool not in MEANINGS:
        guide["status"]["measurement_available"] = False
        notes.append("Unknown schema: do not infer a unit or task from a number alone.")
    if not usable:
        notes.append("Execution success alone is not a valid measurement. Unavailable/null/placeholder values are not evidence of absence.")
    if binding["binding_status"] == "conflict":
        notes.append("Contradictory task bindings: do not assign these values to a task.")

    if tool == CACHED_TOOLS[0]:
        if not binding["subject_tasks"]:
            notes.append("Task identity missing; do not infer the task from class IDs or the proposed Final.")
        for block in ("task", "current_water", "same_index_gain_water"):
            obj = data.get(block)
            if not isinstance(obj, dict):
                continue
            b = "/" + block
            scope = (TASKS.get(binding["subject_tasks"][0], "unbound predicted mask") if block == "task" and len(binding["subject_tasks"]) == 1
                     else {"current_water": "POST water candidates", "same_index_gain_water": "same-pixel-index POST water gain over PRE"}.get(block, "unbound mask"))
            fact(b + "/selected/area_m2", scope + " area", "m2")
            fact(b + "/selected/fraction_of_grid", scope + " share of the whole image", "fraction_0_to_1",
                 denominator(b + "/grid/pixels", "all image pixels"))
            fact(b + "/selected/regions/component_count", scope + " connected regions", "connected_component")
            fact(b + "/entity_count", "real-world entity count", "entity")
            fact(b + "/selected/regions/top_components/0/fraction_of_selected", "largest returned component share of all selected pixels", "fraction_0_to_1",
                 denominator(b + "/selected/pixels", "all selected mask pixels"))
            for i, cls in enumerate(obj.get("selected_class_statistics", [])):
                base = b + f"/selected_class_statistics/{i}"
                fact(base + "/fraction_of_selected", str(cls.get("label", "unnamed native class")) + " share of selected mask", "fraction_0_to_1",
                     denominator(b + "/selected/pixels", "all selected mask pixels"))
            rule(b + "/**/fraction_of_grid", scope + "; denominator = " + b + "/grid/pixels", "fraction_0_to_1")
            rule(b + "/**/area_m2", "Area basis is " + b + "/area_basis, not a surveyed count", "m2")
        if "assessment_scope" in data:
            guide["target_scope"] = data["assessment_scope"]
            for field, meaning, unit in (
                ("queried_entity_count", "supplied queried building IDs", "queried_building_ID_count"),
                ("damage_candidate_entity_count", "queried building IDs with candidate damage", "queried_building_ID_count"),
                ("candidate_entity_count", "queried building IDs with candidate damage", "queried_building_ID_count"),
                ("candidate_area_m2", "candidate damage pixels inside supplied building envelopes", "m2"),
                ("queried_source_road_count", "supplied source road centerlines", "source_centerline_count"),
                ("candidate_source_road_count", "source centerlines with obstacle overlap", "source_centerline_count"),
                ("centerline_overlap_m", "sum of obstacle-overlap intervals on supplied centerlines", "m"),
            ):
                fact("/" + field, meaning, unit)
            notes.append("Queried-ID counts are restricted to supplied geometry, not a whole-image census. Centerline overlap does not establish full-width blockage or network disconnection.")
        notes += ["Connected components are not buildings, people or road segments; entity_count=null means not counted.",
                  "Fractions need x100 only when displayed as %. Pixel coordinates: x right, y down; bbox xyxy is half-open."]
        if "same_index_gain_water" in data:
            notes.append("Same-index water gain requires registration interpretation; it is not automatically abnormal flooding.")
    elif tool == CACHED_TOOLS[2]:
        fact("/weighted_residential_spatial_proxy", "population raster count weighted by footprint/cell overlap", "population_count_proxy")
        fact("/whole_touched_cell_residential_proxy", "sum of whole touched population cells (includes outside footprint)", "population_count_proxy")
        fact("/conditional_estimated_damage_area_m2", "source predicted footprint area", "m2")
        fact("/population_epoch", "population raster reference year", "year")
        notes += ["Population count proxies are NOT %, people/m2, people/pixel, or confirmed occupants.",
                  "Scope is the source mask, not an individual school or building. Weighted and whole-cell sums are different aggregations, not confidence bounds.",
                  "A measured zero proxy does not prove no people are present. Preserve population epoch, coverage and retrospective role."]
    elif tool == CACHED_TOOLS[3]:
        for channel in data.get("channels", {}):
            b = "/channels/" + channel
            for field, den, meaning in (
                ("fraction_of_candidate_in_high_region", "/candidate_pixels", "share of candidate in scene high-value region"),
                ("fraction_of_background_in_high_region", "/background_pixels", "share of background in scene high-value region"),
                ("fraction_of_high_region_covered_by_candidate", b + "/upper_quartile/scene_high_value_pixels", "share of high-value region covered by candidate"),
            ):
                fact(b + "/upper_quartile/" + field, channel + ": " + meaning, "fraction_0_to_1", denominator(den, den))
            fact(b + "/candidate_median_scene_percentile", channel + " candidate median rank within scene", "percentile_0_to_100")
        notes += ["High-value region uses the scene's native upper-quartile threshold including ties.",
                  "Native DEM/slope physical units are uncertified: do not report metres/degrees from stored native values or infer future risk."]
    elif tool == CACHED_TOOLS[4]:
        rule("/scopes/{scope}/buffers_m/{radius}/unique_mapped_road_geometry_length_m", "Mapped road geometry inside this radius and scope, not affected/impassable road length", "m")
        rule("/scopes/{scope}/buffers_m/{radius}/facility_native_ID_counts/{category}", "Distinct mapped OSM IDs, not guaranteed distinct physical facilities", "OSM_ID_count")
        rule("/scopes/{scope}/nearest_within1000m/{category}/distance_m", "Geometric distance from source footprint; not driving distance. null + no_mapped_record means no record returned in search, not distance zero", "m")
        fact("/snapshot_time", "OSM snapshot time", "timestamp")
        notes += ["whole_buffer includes surroundings outside image; in_image clips to image. Keep scope and radius attached to each number.",
                  "No predicted geometry means no context measurement, not zero roads/facilities. Nearby facilities are not necessarily damaged or operating."]
    elif tool == CACHED_TOOLS[1]:
        # No retained TRAIN710 example: expose typed rules, not guessed legacy field conversions.
        rule("/**/intersection_pixels", "Intersection on the explicitly declared shared grid", "pixel")
        notes.append("Preserve input layer names and grid registration. Missing layer/unit/denominator declarations remain unknown; no facility or population inference.")
    elif tool == READ:
        fact("/area_result/candidate_footprint_area/value", "conditional review footprint workload", pointer(data, "/area_result/candidate_footprint_area/unit", "unknown"))
        fact("/region_summary/candidate_pixels", "candidate mask pixels, not entity count", "pixel")
        notes.append("This input supplies candidates, not an observed patient location or a preselected successful route.")
    elif tool == CAPACITY:
        for name, quantity in data.get("quantities", {}).items():
            if isinstance(quantity, dict):
                fact("/quantities/" + name + "/value", name.replace("_", " "), quantity.get("unit", "unknown"))
        notes += ["Resource availability, coverage rate and deadline are assumptions, not measured staffing.",
                  "team_working_day is total workload; working_day is duration with the stated teams. No hours/minutes conversion without working-day hours."]
    elif tool == CONTEXT:
        rule("/access/selected_origins/*/distance_to_stable_impact_m", "Junction-to-impact geometric distance, not a route", "m")
        rule("/hospitals/selected_targets/*/distance_from_reference_to_campus_geometry_m", "Reference-to-campus geometric distance, not a route", "m")
        notes.append("Origins are selected road-network junctions; hospital targets are mapped facilities. Neither implies observed patients, staffed emergency care or a verified safe path.")
    elif tool == ROUTE:
        for field, meaning in (("baseline_length_m", "baseline graph path length"), ("conditional_length_m", "graph path length with excluded edges"), ("length_change_m", "conditional minus baseline length")):
            fact("/recommended/" + field, meaning, "m")
        fact("/recommended/origin_node_id", "recommended start junction ID", "graph_node_ID")
        fact("/recommended/target_node_id", "recommended target node ID", "graph_node_ID")
        notes += ["Recommendation is restricted to returned candidate pairs and the frozen graph; inspect QA_passed and reroute_effect.",
                  "Do not call an unchanged baseline a successful detour. Ordered road names may be a truncated summary; full path remains in its artifact."]
    elif tool == REPORTS:
        fact("/evidence_cutoff", "latest permitted report delivery time", "timestamp")
        notes.append("Keep acquisition and delivery times separate. Reported native quantities are observations, not future outcomes or missing-as-zero labels.")
    elif tool == EVOLUTION:
        unit = pointer(data, "/summary/native_unit", "unknown")
        for field in ("values", "adjacent_deltas", "first_last_delta", "last_pair_delta", "observed_peak_value"):
            fact("/summary/" + field, "observed " + field.replace("_", " "), unit)
        for field in ("adjacent_pct_changes", "first_last_pct_change", "last_pair_pct_change"):
            fact("/summary/" + field, field.replace("_", " "), "percent_already_scaled_100")
        notes += ["Signed changes are later minus earlier; percentage changes use earlier observation as denominator. Null changes are unknown, not zero.",
                  "Peak is only among delivered observations; no continuous-time maximum, forecast or physical recovery inference."]
    elif tool == CHART:
        fact("/artifact_id", "generated timeline artifact", "artifact_ID")
    elif tool == DETAIL:
        guide["detail_origin"] = {k: deepcopy(response.get(k)) for k in ("source_evidence_refs", "json_pointer", "offset", "returned_items", "total_items") if k in response}
        notes.append("Offsets index the source array; this page starts at result index 0. Reuse the source field's task, unit and scope; a detail page is not the whole inventory.")
        # Inherit semantic rules but never copy parent measurements as newly returned facts.
        rules.extend({**deepcopy(rule), "pointer_base": "source_observation.result",
                      "source_evidence_ref": ref}
                     for ref, p in zip(response.get("source_evidence_refs", []), parents)
                     for rule in p.get("field_rules", []))
        origin = response.get("json_pointer", "")
        for parent in parents:
            for item in parent.get("key_facts", []):
                if item["pointer"] == origin and not isinstance(result, (dict, list)):
                    den = deepcopy(item.get("denominator"))
                    if den:
                        den["pointer_base"] = "source_observation.result"
                        den["source_evidence_ref"] = response.get("source_evidence_refs", [None])[0]
                    fact("", item["meaning"], item["unit"], den, item["state"])
    guide["coverage"] = "selected_key_facts_and_named_field_rules_not_all_fields_certified"
    return guide


def annotate_wire(wire, asset=None, parents=()):
    """Add a guide without replacing ANY existing field, value, ref or type."""
    if "evidence_guide" in wire:
        raise ValueError("already_annotated_no_double_projection")
    result = deepcopy(wire)
    result["evidence_guide"] = evidence_guide(wire, asset, parents)
    return result
