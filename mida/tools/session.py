"""Typed capacity parents and final-control boundaries, without answer repair."""
from copy import deepcopy
import math
import re
from mida import protocol_ids
from mida.tools import report_units as previous
from mida.tools import catalog_runtime as ap
from mida.agent.tool_schema import NativeToolProtocolError

FINAL_POLICY = {'tool_choice': 'none', 'implementation': protocol_ids.FINAL_CONTROL}
catalog = previous.catalog
function_catalog = previous.function_catalog
_PSEUDO_CALL = re.compile(r'<\s*/?\s*(?:tool_call|tool_response|tool|parameter|param|function)(?=[\s=>]|$)', re.I)
AREA_ERRORS = {
    'capacity_area_record_required': 'The supplied receipt must contain a metric candidate-area record, not another record type. No capacity was computed.',
    'capacity_area_quantity_required': 'The supplied record has no candidate_footprint_area object. No capacity was computed.',
    'capacity_metric_area_basis_required': 'candidate_footprint_area must carry unit m2 and the declared native-affine candidate-footprint basis. Missing units are not inferred.',
    'capacity_finite_nonnegative_area_required': 'The candidate area value must be a finite nonnegative number, not a string, boolean or missing value. No value was substituted.',
}


def metric_area_quantity(source):
    """Validate the actual parent payload, not merely its producing tool name."""
    ap.base.require(isinstance(source, dict), 'capacity_area_record_required')
    area = source.get('area_result', source)
    ap.base.require(isinstance(area, dict), 'capacity_area_record_required')
    quantity = area.get('candidate_footprint_area')
    ap.base.require(isinstance(quantity, dict), 'capacity_area_quantity_required')
    ap.base.require(quantity.get('unit') == 'm2' and
                    quantity.get('basis') == 'publisher_native_affine_model_candidate_footprint',
                    'capacity_metric_area_basis_required')
    value = quantity.get('value')
    ap.base.require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                    'capacity_finite_nonnegative_area_required')
    return quantity


class BoundarySession(previous.TerminalSession):
    def _call(self, name, args):
        if name == ap.base.CAPACITY:
            # _parent retains same-session receipt, producer and source binding.
            _, source, _ = self._parent(args, 'area_evidence_ref', {ap.base.READ})
            metric_area_quantity(source)
        return super()._call(name, args)

    def dispatch(self, name, arguments):
        original = deepcopy(arguments)
        response = super().dispatch(name, arguments)
        if name == ap.base.CAPACITY and response.get('reason') in AREA_ERRORS:
            response.setdefault('interface_feedback', {}).update(
                message=AREA_ERRORS[response['reason']], arguments_changed=False,
                automatic_retry=False, not_disaster_evidence=True)
        # Existing AP/feedback journals are immutable intermediate-layer logs;
        # this journal is the exact outward response after the boundary layer.
        if self.output is not None:
            with (self.output / 'BOUNDARY_CALLS.jsonl').open('a') as stream:
                stream.write(ap.base.canonical({'tool': name,
                    'arguments': original, 'model_response': response,
                    'response_sha256': ap.base.digest(response), 'automatic_retry': False})+'\n')
        assert arguments == original
        return deepcopy(response)


def normalize_syntax(raw, tools, protocol='qwen35_native'):
    decision = previous.normalize_syntax(raw, tools, protocol)
    if decision['kind'] == 'final' and _PSEUDO_CALL.search(decision['text']):
        raise NativeToolProtocolError('tool_markup_in_final',
            'Tool-control markup is not a Final and is never executed.', raw=raw)
    return decision
