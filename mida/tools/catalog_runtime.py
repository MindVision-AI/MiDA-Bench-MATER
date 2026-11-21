"""Dispatch cache lookups by case and task and use evidence receipts for calculations."""
from copy import deepcopy
import xml.etree.ElementTree as ET

from mida import protocol_ids
from mida.tools.report_analysis import analyze_prefix, chart_svg

from mida.tools import runtime as base
from mida.agent.task_decisions import TASKS
from mida.tools.evidence import annotate_wire, native_view
from mida.tools.split_session import AUX_CASE, has_private_TEST_data, verify_suite
from mida.tools.wire import model_view

VERSION = protocol_ids.CATALOG_RESPONSE
DESCRIPTIONS = {
    base.CACHED_TOOLS[0]: 'Retrieve a recorded specialist assessment for the selected task and current case. Does not rerun a detector.',
    base.CACHED_TOOLS[1]: 'Retrieve recorded candidate geometry intersections for this case, preserving the recorded region and units. No new GIS computation.',
    base.CACHED_TOOLS[2]: 'Retrieve recorded population-grid overlap with the recorded predicted region. Spatial proxy, not a confirmed affected-person count. No new GIS computation.',
    base.CACHED_TOOLS[3]: 'Retrieve recorded candidate/background terrain-channel comparisons. Not a causal risk prediction. No new GIS computation.',
    base.CACHED_TOOLS[4]: 'Retrieve recorded historical road/facility context around the recorded predicted region. No new map query.',
    base.READ: 'Read the recorded candidate-area or road specialist evidence for this case. Not a universal scene overview.',
    base.CONTEXT: 'Read the bound road-access and mapped-hospital context for a returned road evidence receipt. No route is calculated by this call.',
    base.REPORTS: 'Read delivered official reports by the fixed cutoff. Returns all native quantities; does not choose a quantity to analyze.',
    base.CAPACITY: 'Calculate inspection capacity from returned metric candidate area and standing resource assumptions.',
    base.ROUTE: 'Calculate and check routes for all access/hospital pairs in the returned context on its frozen graph. The recommended route is the algorithmic shortest feasible candidate, not a model-selected route.',
    base.EVOLUTION: 'Calculate temporal changes for the exact native quantity and unit chosen by you from returned reports. No automatic choice of metric.',
    base.CHART: 'Render the quantity selected in a returned temporal analysis as SVG.',
    base.DETAIL: 'Read exact same-session source details by JSON Pointer relative to the underlying result. Empty string selects the root; never prefix with /result.',
}
PARAMETERS = {
    'case_id': 'Current observation_id from the input. Not an image ID.',
    'task_id': 'Choose one assessment type from this global enumeration; it is not a scene-specific recommendation.',
    'sequence_id': 'Current observation_id of the delivered-report sequence.',
    'area_evidence_ref': 'Successful same-session mission.read_evidence receipt containing candidate_footprint_area in m2.',
    'road_evidence_ref': 'Successful same-session mission.read_evidence receipt for this road observation.',
    'spatial_context_ref': 'Successful same-session planning.road_service_context receipt.',
    'report_evidence_ref': 'Successful same-session evidence.delivered_reports receipt.',
    'analysis_evidence_ref': 'Successful same-session analysis.impact_evolution receipt.',
    'native_path': 'Three exact native keys in the returned reports. Choose the relevant quantity; do not translate the keys.',
    'native_unit': 'Exact native unit of the quantity you selected.',
    'evidence_ref': 'A successful evidence_ref returned in this session, never an image_ref.',
    'json_pointer': 'JSON Pointer relative to the receipt result root. Empty string means root.',
    'offset': 'Zero-based array offset; use 0 for objects and scalars.',
    'limit': 'Array page size, an integer from 1 through 16.',
}


def catalog():
    tools = deepcopy(base.tool_catalog())
    for t in tools:
        t['description'] = DESCRIPTIONS[t['name']] + ' Missing data returns unavailable, not a negative disaster finding.'
        if t['name'] in base.CACHED_TOOLS:
            p = {'case_id': {'type': 'string', 'minLength': 1}}
            if t['name'] == base.CACHED_TOOLS[0]:
                p['task_id'] = {'type': 'string', 'enum': list(TASKS)}
            t['inputSchema'] = {'type': 'object', 'properties': p, 'required': list(p), 'additionalProperties': False}
        t['inputSchema']['properties'] = {k: {**deepcopy(v), 'description': PARAMETERS[k]}
                                         for k, v in t['inputSchema']['properties'].items()}
    return tools


def function_catalog():
    return [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'],
                                            'parameters': t['inputSchema']}} for t in catalog()]


def validate(name, args):
    # Reuse the project's dependency-free, fail-closed schema subset.
    from mida.agent.tool_schema import validate_call
    base.require(name in {t['name'] for t in catalog()}, 'unknown_runtime_tool')
    try:
        validate_call(name, args, function_catalog())
    except ValueError as exc:
        raise ValueError('arguments_do_not_match_schema') from exc


class APSession:
    def __init__(self, backend):
        if backend.case_id.startswith('M98-') or backend.case_id == AUX_CASE:
            base.require(backend.config.get('suite_split') in {'TEST', 'TEST_AUX_B'}, 'TEST_admission_not_optional')
            verify_suite(backend.config)
        self.backend = backend
        self._assets_sha = base.digest(backend.assets)
        self._attempts = set()
        self.journal = []

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def tools(self):
        return catalog()

    def _select(self, name, task=None):
        # Index cached observations by operation and task.
        matches = [a for a in self.assets.values() if a['tool'] == name and
                   (task is None or a.get('task_id') == task)]
        base.require(bool(matches), 'compatible_public_record_unavailable')
        base.require(len(matches) == 1, 'ambiguous_public_records_not_auto_selected')
        return deepcopy(matches[0])

    def _load(self, asset):
        if asset.get('execution_state') == 'unavailable':
            record = base._source_record(asset['source_ref'])
            base.require(not has_private_TEST_data(record) and record['case_id'] == self.case_id
                         and record['tool'] == asset['tool'], 'public_unavailability_record_required')
            raise ValueError('compatible_public_record_unavailable')
        raw = self.backend._load(asset)
        base.require(not has_private_TEST_data(raw), 'private_answer_in_public_source')
        return raw

    def _parent(self, args, key, expected):
        reference = args[key]
        bound = self.backend._bound(reference, expected)
        base.require(bound['asset_id'] in self.assets, 'primary_evidence_record_required')
        asset = deepcopy(self.assets[bound['asset_id']])
        return reference, deepcopy(self.raw[reference]), asset

    def _finish(self, asset, name, raw, refs, kind):
        # Preserve numerical fields, units, and source details.
        response = self.backend._finish(asset, name, raw, refs, kind)
        if self.output is not None:
            with (self.output / 'AP_EVIDENCE.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(base.canonical({'full_response': response, 'raw_result': raw}) + '\n')
        # Reuse the established readable presentation without adding a plan.
        return native_view(annotate_wire(model_view(response), asset=asset))

    def _call(self, name, args):
        if 'case_id' in args:
            base.require(args['case_id'] == self.case_id, 'cross_scene_call_forbidden')
        if 'sequence_id' in args:
            base.require(args['sequence_id'] == self.case_id, 'cross_sequence_call_forbidden')
        if name == base.DETAIL:
            response = self.backend._detail(args)
            if self.output is not None:
                with (self.output / 'AP_EVIDENCE.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(base.canonical({'full_response': response, 'raw_result': self.raw[response['evidence_ref']]}) + '\n')
            return model_view(response)
        if name in base.CACHED_TOOLS or name in {base.READ, base.CONTEXT, base.REPORTS}:
            asset = self._select(name, args.get('task_id'))
            refs = []
            if name == base.CONTEXT:
                reference, _, parent = self._parent(args, 'road_evidence_ref', {base.READ})
                # Both cached records are unique and bound to this same scene;
                # a different scene/receipt cannot select the context.
                base.require(parent['case_binding'] == asset['case_binding'], 'context_source_case_mismatch')
                refs = [reference]
            raw = self._load(asset)
            if name == base.REPORTS:
                raw.pop('focus', None)  # also absent in subsequent detail reads
            return self._finish(asset, name, raw, refs, 'cached_lookup')
        key, expected = {
            base.CAPACITY: ('area_evidence_ref', {base.READ}),
            base.ROUTE: ('spatial_context_ref', {base.CONTEXT}),
            base.EVOLUTION: ('report_evidence_ref', {base.REPORTS}),
            base.CHART: ('analysis_evidence_ref', {base.EVOLUTION}),
        }[name]
        reference, source, asset = self._parent(args, key, expected)
        # Use the evidence referenced by the current request.
        if name == base.CAPACITY:
            from mida.tools.inspection import ASSUMPTIONS, capacity
            quantity = source.get('area_result', source)['candidate_footprint_area']
            base.require(quantity['unit'] == 'm2' and quantity['basis'] == 'publisher_native_affine_model_candidate_footprint',
                         'native_metric_model_candidate_area_required')
            base.require(self.config.get('standing_resource_policy', ASSUMPTIONS) == ASSUMPTIONS, 'standing_resource_policy_changed')
            raw = {'source_area_evidence_ref': reference, 'assumptions': deepcopy(ASSUMPTIONS),
                   'quantities': capacity(quantity['value'], ASSUMPTIONS), 'worksite_feasibility_known': False}
        elif name == base.ROUTE:
            raw = self.backend._route(source)
            raw['source_spatial_context_ref'] = reference
        elif name == base.EVOLUTION:
            from mida.tools.report_series import summarize
            focus = {'native_path': deepcopy(args['native_path']), 'native_unit': args['native_unit']}
            analysis = analyze_prefix(source['reports'], source['evidence_cutoff'])
            selected = [s for s in analysis['series'] if s['native_path'] == focus['native_path']
                        and s['native_unit'] == focus['native_unit']]
            base.require(len(selected) == 1, 'selected_native_quantity_or_unit_not_in_reports')
            # Return the requested measurement series.
            public_analysis = {k: deepcopy(v) for k, v in analysis.items() if k not in {'series', 'adjacent_comparisons'}}
            public_analysis['series'] = selected
            raw = {'analysis': public_analysis, 'focus': focus, 'series': selected,
                   'source_report_evidence_ref': reference, 'future_reports_used': False}
            if len(selected[0].get('points', [])) == 3 and all(p['status'] == 'KNOWN' for p in selected[0]['points']):
                raw['summary'] = summarize(analysis, focus)
            else:
                # Native series retains four-report TEST support without
                # invoking a three-report teacher's summary formatter.
                raw['summary_status'] = 'native_series_returned_no_complete_three_point_summary'
        else:
            base.require(self.output is not None, 'fresh_output_required_for_chart')
            svg = chart_svg(source['analysis'], {'status': 'SUPPORTED', **source['focus']})
            ET.fromstring(svg)
            path = self.output / ('timeline_' + base.digest(svg)[:16] + '.svg')
            if path.exists():
                base.require(not path.is_symlink() and path.read_text(encoding='utf-8') == svg,
                             'timeline_artifact_content_mismatch')
            else:
                with path.open('x', encoding='utf-8') as stream:
                    stream.write(svg)
            raw = {'artifact_id': path.name, 'artifact_type': 'image/svg+xml', 'artifact_sha256': base.file_sha(path),
                   'source_analysis_evidence_ref': reference}
        return self._finish(asset, name, raw, [reference], 'local_render' if name == base.CHART else 'local_calculation')

    def dispatch(self, name, arguments):
        original = deepcopy(arguments)
        try:
            base.require(base.digest(self.config) == self.backend._config_sha and base.digest(self.assets) == self._assets_sha,
                         'frozen_runtime_config_changed')
            if self.config.get('suite_split'):
                verify_suite(self.config)
            validate(name, arguments)
            key = base.digest([name, arguments])
            base.require(key not in self._attempts, 'identical_call_already_attempted')
            self._attempts.add(key)
            response = self._call(name, deepcopy(arguments))
        except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            # Do not disclose paths, alternative scene-specific tools or args.
            response = {'version': VERSION, 'status': 'unavailable', 'case_id': self.case_id, 'tool': name,
                        'reason': reason, 'execution_kind': 'not_executed', 'new_model_calls': 0, 'new_detector_calls': 0,
                        'interface_feedback': {'message': 'Check the declared parameter types, current scene and returned receipt. Missing evidence is not a negative result.',
                                               'arguments_changed': False, 'automatic_retry': False}}
        entry = {'sequence': len(self.journal) + 1, 'tool': name, 'arguments': original,
                 'model_response': deepcopy(response), 'response_sha256': base.digest(response),
                 'teacher_order_enforced': False, 'automatic_retry': False}
        self.journal.append(entry)
        if self.output is not None:
            with (self.output / 'AP_CALLS.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(base.canonical(entry) + '\n')
        return deepcopy(response)
