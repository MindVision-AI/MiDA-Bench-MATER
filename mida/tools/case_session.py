"""Validate evaluation scenes and dispatch their tool calls."""
from copy import deepcopy
from pathlib import Path
import json,secrets
from mida import protocol_ids
from mida.tools import runtime as base
from mida.tools.aligned_session import AlignedTestSession
from mida.tools.split_session import has_private_TEST_data

class AuxiliaryTestSession(AlignedTestSession):
    def __init__(self,config,output_dir=None):
        base.require(config.get('suite_version')==protocol_ids.AUXILIARY_SUITE and config.get('suite_split')=='TEST_AUX_B','auxiliary_evaluation_config_required')
        base.require(config.get('version')==base.VERSION and not has_private_TEST_data(config),'public_auxiliary_config_required')
        base.require(config.get('availability_policy')=='input_modality_uniform_or_on_demand_not_gold_selected','uniform_modality_policy_required')
        f,_=base.verified_file(config['suite_roster_ref']);roster=json.loads(f.read_text())
        ids=[r['case_id'] for r in roster]
        base.require(ids==config['allowed_case_ids'] and len(set(ids))==len(ids) and config['case_id'] in ids,'locked_unique_auxiliary_roster_required')
        base.require(all(r.get('split')=='TEST_AUX_B' and r.get('original_episode_id') for r in roster) and not has_private_TEST_data(roster),'public_TEST_identities_required')
        self.suite_identity=deepcopy(roster[ids.index(config['case_id'])]);self.config=deepcopy(config);self._config_sha=base.digest(config)
        self.case_id=config['case_id'];self.assets={};allowed={r['name'] for r in base.tool_catalog()}-{base.DETAIL}
        for asset in config.get('assets',[]):
            identifier=asset['asset_id']
            base.require(identifier not in self.assets and asset['tool'] in allowed and asset.get('case_binding',{}).get('case_id')==self.case_id,'unique_case_bound_public_asset_required')
            base.require(asset.get('runtime_visible',True) is True and asset.get('evidence_lane')!='private_native_annotation_target','no_private_reference_assets')
            self.assets[identifier]=deepcopy(asset)
        for a in self.assets.values():base.require(set(a.get('depends_on',[]))<=set(self.assets) and a['asset_id'] not in a.get('depends_on',[]),'bound_dependencies_required')
        self.output=Path(output_dir).resolve() if output_dir is not None else None
        if self.output is not None:
            base.require(not self.output.exists(),'fresh_runtime_output_required');self.output.mkdir(parents=True)
        self.nonce=secrets.token_hex(16);self.returned,self.raw,self.completed,self.journal={},{},{},[];self._used=set()

    def validate_suite_again(self):
        f,_=base.verified_file(self.config['suite_roster_ref']);rows=json.loads(f.read_text())
        base.require([r['case_id'] for r in rows]==self.config['allowed_case_ids'] and self.suite_identity in rows,'auxiliary_roster_changed')

from mida.tools.session import BoundarySession
class AuxiliaryAPSession(BoundarySession):
    """Dispatch tool calls against the evaluation roster."""
    def dispatch(self,name,arguments):
        from mida.agent.tool_schema import validate_call
        original=deepcopy(arguments)
        try:
            base.require(base.digest(self.config)==self.backend._config_sha and base.digest(self.assets)==self._assets_sha,'frozen_runtime_config_changed')
            self.backend.validate_suite_again()
            functions=[{'type':'function','function':{'name':t['name'],'description':t['description'],'parameters':t['inputSchema']}} for t in self.tools()]
            validate_call(name,arguments,functions)
            key=base.digest([name,arguments]);base.require(key not in self._attempts,'identical_call_already_attempted');self._attempts.add(key)
            response=self._call(name,deepcopy(arguments))
        except (ValueError,KeyError,IndexError,TypeError,OSError,OverflowError) as exc:
            response={'version':protocol_ids.UNAVAILABLE_RESPONSE,'status':'unavailable','case_id':self.case_id,'tool':name,
                'reason':str(exc) if isinstance(exc,ValueError) else type(exc).__name__,'execution_kind':'not_executed',
                'new_model_calls':0,'new_detector_calls':0,'not_negative_evidence':True}
        entry={'sequence':len(self.journal)+1,'tool':name,'arguments':original,'model_response':deepcopy(response),
            'response_sha256':base.digest(response),'teacher_order_enforced':False,'automatic_retry':False}
        self.journal.append(entry)
        if self.output is not None:
            with (self.output/'AP_CALLS.jsonl').open('a') as f:f.write(base.canonical(entry)+'\n')
        return response
