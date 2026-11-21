"""Exact ASCII suffix automaton: no per-token device-to-host synchronization.

For the pinned Qwen ByteLevel decoder with cleanup disabled. All alternative
tokenizations of </tool_call> are handled, including split and overhang tokens.
Only stopping transport changes; the model forward/decoder remains untouched.
"""
import hashlib,json
import torch
from mida.agent.qwen_generation import TOOL_BOUNDARY


def advance(pattern, state, text):
    suffix=(pattern[:state]+text)[-len(pattern):]
    for n in range(len(pattern),0,-1):
        if suffix.endswith(pattern[:n]):return n
    return 0


def table_for_texts(texts,pattern=TOOL_BOUNDARY):
    assert pattern.isascii() and pattern
    # int16 is sufficient for a 12-byte pattern; state indices use int64.
    return torch.tensor([[advance(pattern,s,t) for s in range(len(pattern)+1)]
                         for t in texts],dtype=torch.int16)


def compile_table(tokenizer):
    cached=getattr(tokenizer,'_mida_tool_boundary_table',None)
    if cached is not None:return cached
    backend=json.loads(tokenizer.backend_tokenizer.to_str())
    assert backend['decoder']['type']=='ByteLevel'
    assert tokenizer.clean_up_tokenization_spaces is False
    vocab=tokenizer.get_vocab();capacity=((max(vocab.values())+256)//256)*256
    # Unknown/unassigned model-vocab IDs decode to empty strings in Tokenizers.
    texts=tokenizer.batch_decode([[i] for i in range(capacity)],
        skip_special_tokens=False,clean_up_tokenization_spaces=False)
    assert len(texts)==capacity and all(isinstance(t,str) for t in texts)
    table=table_for_texts(texts)
    receipt={'pattern':TOOL_BOUNDARY,'decoder':'ByteLevel','cleanup':False,
        'capacity':capacity,'states':len(TOOL_BOUNDARY)+1,
        'table_sha256':hashlib.sha256(table.numpy().tobytes()).hexdigest(),
        'whole_marker_ids':tokenizer.encode(TOOL_BOUNDARY,add_special_tokens=False),
        'alternative_tokenizations_supported':True,'overhang_is_not_a_stop':True}
    tokenizer._mida_tool_boundary_table = (table, receipt, {})
    return tokenizer._mida_tool_boundary_table


class TensorRowBoundary:
    """Track the first complete tool-call delimiter for each batch row."""
    def __init__(self,tokenizer,width,count):
        self.table_cpu,self.receipt,self.device_tables=compile_table(tokenizer)
        self.width,self.count=width,count
        self.state=None;self.first=None;self.last_length=0;self._lengths=None

    def __call__(self,input_ids,scores,**kwargs):
        # Only tensor shapes and GPU tensors are inspected; never .item/list/cpu.
        n=input_ids.shape[1]-self.width
        assert input_ids.shape[0]==self.count and n==self.last_length+1
        device=input_ids.device;key=str(device)
        if key not in self.device_tables:self.device_tables[key]=self.table_cpu.to(device)
        if self.state is None:
            self.state=torch.zeros(self.count,dtype=torch.long,device=device)
            self.first=torch.full((self.count,),-1,dtype=torch.long,device=device)
        self.state=self.device_tables[key][input_ids[:,-1],self.state].long()
        found=(self.first<0)&(self.state==len(TOOL_BOUNDARY))
        self.first=torch.where(found,n,self.first)
        self.last_length=n
        return self.first>=0

    @property
    def lengths(self):
        # Called only AFTER model.generate has finished, once per batch.
        if self._lengths is None:
            self._lengths=[None if v<0 else v for v in self.first.detach().cpu().tolist()] if self.first is not None else [None]*self.count
        return self._lengths
