"""Bounded batching that separates text-only inputs and per-scene context caps."""
from concurrent.futures import Future
from queue import Queue,Empty
from threading import Thread
from pathlib import Path
import time
from mida.agent.qwen_generation import _digest, _new_json
from mida.agent.token_budget import encode_request


class SafeBatchService:
    def __init__(self,generator):
        self.generator=generator;self.contract=generator.contract;self.queue=Queue();self.error=None
        self.thread=Thread(target=self._run,daemon=True);self.thread.start()

    def generate(self,request,folder):
        if self.error is not None:raise RuntimeError('batch_service_failed_no_retry') from self.error
        future=Future();self.queue.put((request,folder,future));return future.result()

    def _run(self):
        while True:
            item=self.queue.get()
            if item is None:return
            group=[item];end=time.monotonic()+.15
            while len(group)<4:
                try:group.append(self.queue.get(timeout=max(0,end-time.monotonic())))
                except Empty:break
            try:
                partitions={}
                for req,folder,future in group:
                    g=self.generator.g
                    try:encoded,_=encode_request(req,g.registry,g.processor,g.asset_root)
                    except ValueError as exc:
                        if str(exc)!='Processed context budget exceeded; no truncation or model attempt':raise
                        path=Path(folder);path.mkdir(parents=True,exist_ok=False)
                        result={'request_sha256':_digest(req),'context_limit_before_model':True,
                                'model_attempted':False,'generation_calls':0,'error':str(exc)}
                        _new_json(path/'REQUEST.json',req);_new_json(path/'CONTEXT_LIMIT.json',result)
                        future.set_result(result);continue
                    key=tuple(sorted(encoded));partitions.setdefault(key,[]).append((req,folder,future))
                for values in partitions.values():
                    results=self.generator.generate_many([v[0] for v in values],[v[1] for v in values])
                    for v,r in zip(values,results):v[2].set_result(r)
            except BaseException as exc:
                self.error=exc
                for _,_,future in group:
                    if not future.done():future.set_exception(exc)
                while True:
                    try:v=self.queue.get_nowait()
                    except Empty:break
                    if v is not None:v[2].set_exception(exc)
                return

    def close(self):
        self.queue.put(None);self.thread.join(timeout=5)
