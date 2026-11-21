"""Mask native tool-call delimiters during the final reporting turn."""
from pathlib import Path
import hashlib
import json
import torch
from mida import protocol_ids
from mida.agent.qwen_batch import BatchGenerator as PreviousBatch
from mida.agent.qwen_generation import _new_json

PATTERNS = ('<tool_call', '</tool_call')
POLICY = {'tool_choice': 'none', 'implementation': protocol_ids.FINAL_CONTROL}
PREFIXES = tuple(sorted({p[:n] for p in PATTERNS for n in range(len(p))}, key=lambda s:(len(s),s)))
PREFIX_IDS = {p:i for i,p in enumerate(PREFIXES)}
SUFFIXES = sorted(PREFIXES[1:], key=len, reverse=True)


def transition(state, text):
    joined = PREFIXES[state] + text.lower()
    forbidden = any(p in joined for p in PATTERNS)
    for prefix in SUFFIXES:
        if joined.endswith(prefix):
            return PREFIX_IDS[prefix], forbidden
    return 0, forbidden


def compile_texts(texts):
    pairs = [[transition(s,t) for t in texts] for s in range(len(PREFIXES))]
    return (torch.tensor([[v[0] for v in row] for row in pairs], dtype=torch.int16),
            torch.tensor([[v[1] for v in row] for row in pairs], dtype=torch.bool))


def compile_tokenizer(tokenizer, capacity):
    backend=json.loads(tokenizer.backend_tokenizer.to_str())
    assert backend['decoder']['type']=='ByteLevel' and tokenizer.clean_up_tokenization_spaces is False
    assert capacity > max(tokenizer.get_vocab().values())
    texts=tokenizer.batch_decode([[i] for i in range(capacity)], skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False)
    table,mask=compile_texts(texts)
    receipt={'patterns':list(PATTERNS),'case_insensitive':True,'capacity':capacity,'states':len(PREFIXES),
        'split_and_overhang_tokens_supported':True,
        'table_sha256':hashlib.sha256(table.numpy().tobytes()).hexdigest(),
        'mask_sha256':hashlib.sha256(mask.numpy().tobytes()).hexdigest(),
        'semantic_constraints':False,'raw_rewriting':False}
    return table,mask,receipt


class FinalOnlyProcessor:
    def __init__(self, table, mask, active, width):
        self.table, self.mask, self.active = table, mask, active
        self.width, self.last_n, self.state = width, -1, None
        self.interventions = None

    def __call__(self, input_ids, scores):
        if self.state is None:
            self.table, self.mask = self.table.to(scores.device), self.mask.to(scores.device)
            self.active = torch.tensor(self.active, dtype=torch.bool, device=scores.device)
            self.state = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
            self.interventions = torch.zeros_like(self.state)
        n = input_ids.shape[1] - self.width
        assert scores.shape[0] == self.state.shape[0] and scores.shape[1] == self.table.shape[1]
        assert n == self.last_n + 1, 'Expected one greedy generation step at a time'
        if n:
            self.state = self.table[self.state, input_ids[:, -1]].long()
        forbidden = self.mask[self.state] & self.active[:, None]
        preferred = scores.argmax(dim=-1)
        self.interventions += forbidden.gather(1, preferred[:, None]).squeeze(1).long()
        self.last_n = n
        return scores.masked_fill(forbidden, -float('inf'))


class GenerateProxy:
    """Apply token masking for one synchronous GPU batch."""
    def __init__(self, model, table, mask, active):
        self.model, self.table, self.mask, self.active = model, table, mask, active
        self.processor = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, *args, **kwargs):
        from transformers import LogitsProcessorList
        assert 'logits_processor' not in kwargs and not args
        self.processor = FinalOnlyProcessor(self.table, self.mask, self.active, kwargs['input_ids'].shape[1])
        return self.model.generate(**kwargs, logits_processor=LogitsProcessorList([self.processor]))


class BatchGenerator(PreviousBatch):
    def __init__(self, delegate, output):
        super().__init__(delegate, output)
        capacity=delegate.model.get_output_embeddings().weight.shape[0]
        self.table,self.mask,self.mask_receipt=compile_tokenizer(delegate.processor.tokenizer,capacity)
        assert all(not bool(self.mask[:,i].any()) for i in delegate.eos_ids), 'EOS must remain allowed'
        self.contract['final_only_policy']={**POLICY,**self.mask_receipt,
            'only_rows_explicitly_marked':True,'earlier_generation_parameters_unchanged':True}
        self.contract['batch_transport']['identical_decode_parameters']=False
        self.contract['batch_transport']['decode_difference']='Only final-only rows mask both native tool boundary prefixes.'

    def generate_many(self, requests, folders):
        active=[]
        for req in requests:
            policy=req.get('generation_policy')
            assert policy is None or policy==POLICY,'Unsupported generation policy'
            assert policy is None or req.get('tools')==[],'Final-only requests must remove tools'
            active.append(policy is not None)
        original=self.g.model
        proxy=GenerateProxy(original,self.table,self.mask,active)
        if any(active):self.g.model=proxy
        try:results=super().generate_many(requests,folders)
        finally:self.g.model=original
        counts=proxy.processor.interventions.detach().cpu().tolist() if proxy.processor is not None else [0]*len(active)
        for flag,count,req,folder,result in zip(active,counts,requests,folders,results):
            markers=[p for p in PATTERNS if p in result['text'].lower()]
            _new_json(Path(folder)/'FINAL_ONLY_PROOF.json',{'request_sha256':result['request_sha256'],
                'enforced':flag,'policy':req.get('generation_policy'),
                'masked_preferred_token_steps':count,'raw_output_unchanged':True,
                'control_prefix_present':bool(markers),'matched_control_prefixes':markers,'extra_generation':False})
            if flag:assert not markers,'Native call boundary escaped mask'
        return results
