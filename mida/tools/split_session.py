"""Validate test rosters and compute native time series from delivered reports."""
from copy import deepcopy
import json
from pathlib import Path
import secrets

from mida.tools import runtime as base
from mida.tools.wire import model_view, wire_sidecar

PROJECT = base.PROJECT
AUX_CASE = 'EMSR768:AOI01:native-report-sequence'
TEST_CASES = [f'M98-{i:03d}' for i in range(1, 601)]
_FORBIDDEN = {'gold', 'labels', 'annotations', 'native_target', 'native_targets', 'teacher', 'teachers',
              'final', 'final_zh', 'teacher_final', 'reference_final', 'expected_final', 'structured_final',
              'reference_answer', 'reference_answers', 'private_reference', 'private_native_reference',
              'targets', 'expected_answer', 'answers'}


def has_private_TEST_data(value):
    if base._private(value):
        return True
    if isinstance(value, dict):
        return any(str(k).lower() in _FORBIDDEN for k in value) or any(has_private_TEST_data(v) for v in value.values())
    return isinstance(value, list) and any(has_private_TEST_data(v) for v in value)


def verify_suite(config):
    base.require(config.get('suite_split') in {'TEST', 'TEST_AUX_B'}, 'explicit_TEST_suite_split_required')
    expected = TEST_CASES if config['suite_split'] == 'TEST' else [AUX_CASE]
    base.require(config.get('allowed_case_ids') == expected, 'exact_ordered_TEST_suite_allowlist_required')
    binding = config.get('suite_roster_ref')
    base.require(isinstance(binding, dict) and set(binding) == {'path', 'sha256'}, 'locked_public_suite_roster_required')
    path, _ = base.verified_file(binding)
    roster = json.loads(path.read_text(encoding='utf-8'))
    base.require(isinstance(roster, list) and not has_private_TEST_data(roster)
                 and all(isinstance(r, dict) for r in roster), 'public_suite_roster_array_required')
    base.require([r.get('case_id') for r in roster] == expected, 'exact_public_TEST_roster_order_required')
    base.require(all(isinstance(r.get('original_episode_id'), str) and r['original_episode_id'] for r in roster),
                 'explicit_original_TEST_identity_required')
    base.require(len({r['original_episode_id'] for r in roster}) == len(roster), 'unique_original_TEST_identities_required')
    case = config.get('case_id')
    base.require(isinstance(case, str) and case in expected, 'case_not_in_frozen_TEST_suite')
    row = roster[expected.index(case)]
    if 'original_episode_id' in config:
        base.require(config['original_episode_id'] == row['original_episode_id'], 'TEST_original_identity_mismatch')
    return deepcopy(row)


class TestUnifiedSession(base.UnifiedSession):
    """Same execution/catalog/session refs, explicit TEST roster admission."""
    __test__ = False

    def __init__(self, config, output_dir=None):
        base.require(isinstance(config, dict) and config.get('version') == base.VERSION
                     and not has_private_TEST_data(config), 'public_TEST_runtime_config_required')
        self.suite_identity = verify_suite(config)
        self.config = deepcopy(config)
        self._config_sha = base.digest(config)
        self.case_id = config['case_id']
        self.assets = {}
        allowed_tools = {t['name'] for t in base.tool_catalog()} - {base.DETAIL}
        for asset in config.get('assets', []):
            identifier = asset['asset_id']
            base.require(identifier not in self.assets and asset['tool'] in allowed_tools, 'unique_registered_asset_required')
            base.require(asset.get('case_binding', {}).get('case_id') == self.case_id, 'asset_case_scope_required')
            base.require(asset.get('runtime_visible', True) is True and asset.get('evidence_lane') != 'private_native_annotation_target',
                         'private_reference_asset_forbidden')
            self.assets[identifier] = deepcopy(asset)
        for asset in self.assets.values():
            base.require(set(asset.get('depends_on', [])) <= set(self.assets)
                         and asset['asset_id'] not in asset.get('depends_on', []), 'bound_dependency_assets_required')
        self.output = Path(output_dir).resolve() if output_dir is not None else None
        if self.output is not None:
            base.require(not self.output.exists(), 'fresh_runtime_output_required')
            self.output.mkdir(parents=True)
        self.nonce = secrets.token_hex(16)
        self.returned, self.raw, self.completed, self.journal = {}, {}, {}, []
        self._used = set()

    def _asset(self, name, args):
        base.verified_file(self.config['suite_roster_ref'])
        return super()._asset(name, args)

    def _load(self, asset):
        record = base._source_record(asset['source_ref'])
        base.require(not has_private_TEST_data(record), 'private_TEST_gold_or_Final_source_forbidden')
        return super()._load(asset)

    def _execute(self, asset, name, args, refs):
        if name not in {base.REPORTS, base.EVOLUTION}:
            # All five cached T1/T2 tools, bounded detail, capacity native-area
            # guard, route, and generic SVG renderer stay exactly unchanged.
            return super()._execute(asset, name, args, refs)
        base.require(self.config['suite_split'] == 'TEST_AUX_B' and self.case_id == AUX_CASE,
                     'four_report_temporal_TEST_AUX_scope_required')
        from mida.tools import report_analysis as temporal
        from mida.tools.report_fields import validate_reports
        if name == base.REPORTS:
            raw = self._load(asset)
            base.require(raw.get('sequence_id') == self.case_id and len(raw.get('reports', [])) == 4,
                         'same_sequence_four_report_observation_required')
            base.require(all(temporal.time(r['delivery_time']) <= temporal.time(raw['evidence_cutoff']) for r in raw['reports']),
                         'all_four_reports_delivered_by_cutoff_required')
            validate_reports(raw['reports'])
            focus = temporal.select_focus(raw['reports'])
            raw['focus'] = {'native_path': focus['native_path'], 'native_unit': focus['native_unit']}
            return self._finish(asset, name, raw, refs, 'cached_lookup')
        self._load(asset)  # Verify the source asset before computing the series.
        reference, source, _ = self._dependencies(args, 'report_evidence_ref', {base.REPORTS})
        base.require(refs == [reference], 'bound_primary_dependency_required')
        focus = temporal.select_focus(source['reports'])
        base.require(args['native_path'] == focus['native_path'] and args['native_unit'] == focus['native_unit'],
                     'returned_exact_native_focus_required')
        analysis = temporal.analyze_prefix(source['reports'], source['evidence_cutoff'])
        series = [s for s in analysis['series'] if s['native_path'] in [focus['native_path'], list(temporal.FOCUS_PATHS[1])]]
        raw = {'analysis': {k: deepcopy(v) for k, v in analysis.items() if k not in {'series', 'adjacent_comparisons'}},
            'focus': {'native_path': focus['native_path'], 'native_unit': focus['native_unit']},
            'summary': temporal.summarize(analysis, focus), 'series': series,
            'source_report_evidence_ref': reference, 'all_reports_available_before_task_decision': True,
            'future_reports_used': False}
        raw['analysis']['series'] = series
        return self._finish(asset, name, raw, refs, 'local_calculation')


class TestUnifiedSessionR1(TestUnifiedSession):
    """Return the model view and record full response metadata."""
    __test__ = False

    def __init__(self, config, output_dir=None):
        super().__init__(config, output_dir)
        self.wire_receipts = []

    def dispatch(self, name, arguments):
        full = super().dispatch(name, arguments)
        wire = model_view(full)
        receipt = {'sequence': len(self.wire_receipts) + 1, 'tool': name,
                   'arguments': deepcopy(arguments), **wire_sidecar(full)}
        self.wire_receipts.append(receipt)
        if self.output is not None:
            with (self.output / 'MODEL_WIRE_CALLS.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(base.canonical({**receipt, 'model_response': wire}) + '\n')
        return wire
