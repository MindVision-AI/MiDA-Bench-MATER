"""Handle cached evidence availability for evaluation scenes."""
from mida.tools import runtime as base
from mida.tools.split_session import TestUnifiedSessionR1,has_private_TEST_data


class AlignedTestSession(TestUnifiedSessionR1):
    __test__=False

    def __init__(self,config,output_dir=None):
        base.require(config.get('availability_policy')=='input_modality_uniform_or_on_demand_not_gold_selected',
            'uniform_public_modality_availability_required')
        base.require(not config.get('reference_execution_only') and not config.get('availability_may_include_private_condition_selected_evidence'),
            'gold_selected_reference_config_not_deployment_input')
        super().__init__(config,output_dir)

    def _execute(self,asset,name,args,refs):
        if asset.get('execution_state')=='unavailable':
            record=base._source_record(asset['source_ref'])
            base.require(not has_private_TEST_data(record) and record['case_id']==self.case_id and record['tool']==name,
                'public_unavailability_record_required')
            return {'version':base.VERSION,'status':'unavailable','tool':name,'case_id':self.case_id,
                'task_id':asset.get('task_id'),'reason':record['reason'],'execution_kind':'not_executed',
                'whole_mission_negative':None,'new_model_calls':0,'new_detector_calls':0}
        return super()._execute(asset,name,args,refs)
