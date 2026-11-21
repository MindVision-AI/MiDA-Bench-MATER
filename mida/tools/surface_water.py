"""Additive actual-raster temporal measurement; no annotations or Agent inference."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import secrets
from mida.tools.runtime import canonical,digest,file_sha,pointer
TOOL='analysis.surface_water_evolution'
SPEC={'name':TOOL,'description':'Measure observed surface-water changes from the delivered, co-registered dated raster products. Uses only common observable support. Water products are not flood truth. Missing data returns unavailable.',
      'inputSchema':{'type':'object','properties':{'case_id':{'type':'string','minLength':1}},'required':['case_id'],'additionalProperties':False}}

def timestamp(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
def checked(ref):
    p=Path(ref['path'])
    if file_sha(p)!=ref['sha256']:raise ValueError('source_hash_mismatch')
    return p

def compute(spec):
    import numpy as np,rasterio
    from PIL import Image
    fs=spec['frames'];assert len(fs)>=3
    assert len({f['date'] for f in fs})==len(fs) and sorted(f['date'] for f in fs)==[f['date'] for f in fs]
    cutoff=timestamp(spec['decision_time']);arrays=[];grid=None
    common=np.asarray(Image.open(checked(spec['common_valid_mask'])))!=0
    for f in fs:
        assert timestamp(f['acquisition_time'])<=timestamp(f['product_generation_time'])<=cutoff
        assert timestamp(f['delivered_at'])<=cutoff
        checked(f['RGB_display']);checked(f['RGB_native'])
        with rasterio.open(checked(f['water_window'])) as src:
            current=(str(src.crs),tuple(src.transform),src.width,src.height)
            assert src.count==1 and src.crs.is_projected
            if grid is None:grid=current
            assert grid==current
            a=src.read(1);assert a.shape==common.shape and set(np.unique(a))<={0,1,2,252,253,254,255}
            assert np.isin(a[common],[0,1,2]).all()
            arrays.append(a)
    assert float(common.mean())>=.8
    transform=grid[1];pixel_area=abs(transform[0]*transform[4]-transform[1]*transform[3]);assert abs(pixel_area-900)<1e-6
    unit=pixel_area/10000;first=arrays[0];series=[]
    for f,a in zip(fs,arrays):
        series.append({'date':f['date'],'open_water_area_ha':int(((a==1)&common).sum())*unit,
            'partial_water_footprint_ha':int(((a==2)&common).sum())*unit,
            'new_open_water_relative_first_ha':int(((a==1)&(first==0)&common).sum())*unit,
            'no_longer_open_water_relative_first_ha':int(((a==0)&(first==1)&common).sum())*unit,
            'source_product':f['source_product'],'acquisition_time':f['acquisition_time'],
            'product_generation_time':f['product_generation_time'],'water_sha256':f['water_window']['sha256']})
    differences=[{'from':x['date'],'to':y['date'],'open_water_change_ha':y['open_water_area_ha']-x['open_water_area_ha']}
        for x,y in zip(series,series[1:])]
    return {'case_id':spec['case_id'],'series':series,'intervals':differences,'unit':'ha',
        'common_observable_area_ha':int(common.sum())*unit,'common_valid_fraction':float(common.mean()),
        'measurement_resolution_m':30,'RGB_resolution_m':10,'source_type':'OPERA_DSWx_HLS_B01_WTR_and_Sentinel2_RGB',
        'class_semantics':{'0':'not_water','1':'open_water','2':'partial_water','252':'snow_ice','253':'cloud_or_shadow','254':'ocean','255':'no_data'},
        'partial_water_is_full_cell_footprint_not_fractional_open_water_area':True,
        'observation_mode':'historical_delivered_package','decision_time':spec['decision_time'],
        'unobserved_dates_or_peak_not_inferred':True,'native_gold_used':False,'independent_human_gold':False,
        'boundary':'Observed water change, not independently validated abnormal flood extent or a claim of real-time product availability.'}

class TemporalSession:
    def __init__(self,base,config,output):
        self.base=base;self.config=deepcopy(config);self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.receipts={};self.attempts=set();self.nonce=secrets.token_hex(16);self.config_sha=digest(config)
    def tools(self):return self.base.tools()+[deepcopy(SPEC)]
    def dispatch(self,name,args):
        own_detail=name=='evidence.read_detail' and args.get('evidence_ref') in self.receipts
        if name!=TOOL and not own_detail:return self.base.dispatch(name,args)
        try:
            if digest(self.config)!=self.config_sha:raise ValueError('frozen_temporal_config_changed')
            if hasattr(self.base,'validate_suite_again'):self.base.validate_suite_again()
            key=digest([name,args])
            if key in self.attempts:raise ValueError('identical_call_already_attempted')
            self.attempts.add(key)
            if own_detail:
                if set(args)!={'evidence_ref','json_pointer','offset','limit'}:raise ValueError('detail_arguments_invalid')
                if type(args['offset']) is not int or args['offset']<0 or type(args['limit']) is not int or not 1<=args['limit']<=16:raise ValueError('detail_page_invalid')
                value=pointer(self.receipts[args['evidence_ref']],args['json_pointer'])
                if isinstance(value,list):value=value[args['offset']:args['offset']+args['limit']]
                elif args['offset']!=0:raise ValueError('non_array_offset_must_be_zero')
                response={'status':'ok','tool':name,'case_id':self.config['case_id'],
                    'evidence_ref':'temporal_detail306_'+digest([self.nonce,args])[:24],
                    'result':deepcopy(value),'source_evidence_refs':[args['evidence_ref']]}
                with (self.output/'TEMPORAL_CALLS.jsonl').open('a') as f:f.write(canonical({'tool':name,'arguments':args,'response':response})+'\n')
                return response
            if set(args)!={'case_id'} or args['case_id']!=self.config['case_id']:raise ValueError('case_binding_mismatch')
            spec=self.config.get('temporal_rasters')
            if spec is None:raise ValueError('compatible_temporal_rasters_not_delivered')
            assert spec['case_id']==args['case_id']
            result=compute(spec);response={'status':'ok','tool':name,'case_id':args['case_id'],
                'evidence_ref':'temporal306_'+digest([self.nonce,spec['case_id'],result])[:24],'result':result}
            self.receipts[response['evidence_ref']]=deepcopy(result)
        except (ValueError,AssertionError,KeyError,OSError) as exc:
            response={'status':'unavailable','tool':name,'reason':str(exc) or type(exc).__name__,'not_negative_evidence':True}
        with (self.output/'TEMPORAL_CALLS.jsonl').open('a') as f:f.write(canonical({'tool':name,'arguments':args,'response':response})+'\n')
        return response
