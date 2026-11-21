"""Budget, exact-once partitioning and native batch invariants for B1099."""
from collections import Counter
from unittest import SkipTest, TestCase

from mida.training import executor as trainer


def entries():
    return [{'id':f'train-{i:04d}','tokens':3000+(i*71)%6500} for i in range(1099)]


class ExecutorTrainingTests(TestCase):
    def test_current_fixed_training_budget(self):
        c=trainer.CONFIG
        assert c['records']==1099 and c['world_size']==3
        assert c['microbatch_per_gpu']==3 and c['global_batch']==9
        assert c['epochs']==2 and c['optimizer_updates']==246
        assert c['record_presentations']==2198 and c['gradient_accumulation']==1
        assert c['selection']=='fixed_final_epoch2_only'
        assert c['truncation'] is False and c['packing'] is False


    def test_every_teacher_exactly_once_each_epoch_without_test_selection(self):
        data=entries();plan=trainer.update_plan(data)
        assert len(plan)==246 and plan==trainer.update_plan(data)
        for epoch in (1,2):
            groups=[g for g in plan if g['epoch']==epoch]
            assert len(groups)==123
            assert Counter(x for g in groups for x in g['record_ids'])==Counter(e['id'] for e in data)
            assert Counter(len(g['record_ids']) for g in groups)=={9:121,5:2}


    def test_three_nonempty_disjoint_ranks_and_no_dummy_tail(self):
        for group in trainer.update_plan(entries()):
            parts=[trainer.partition(group,r) for r in range(3)]
            assert all(1<=len(p)<=3 for p in parts)
            assert Counter(x for p in parts for x in p)==Counter(group['record_ids'])
            assert not (set(parts[0])&set(parts[1]) or set(parts[1])&set(parts[2]) or set(parts[0])&set(parts[2]))


    def test_token_normalization_compensates_DDP_average(self):
        assert trainer.loss_scale(300)==3/300


    def test_native_three_record_collation(self):
        try:
            import torch
        except ImportError:
            raise SkipTest('PyTorch is required for tensor collation') from None
        records=[]
        for n in (5,8,6):
            ids=torch.arange(n,dtype=torch.long).unsqueeze(0)
            labels=ids.clone();labels[:,:2]=-100
            records.append({'inputs':{'input_ids':ids,'attention_mask':torch.ones_like(ids)},'labels':labels})
        batch=trainer.collate_records(records,pad_token_id=0)
        assert batch['input_ids'].shape==(3,8)
        assert int((batch['labels'][:,1:]!=-100).sum())==sum(r['inputs']['input_ids'].shape[1]-2 for r in records)
