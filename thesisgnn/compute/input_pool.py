"""Event-ordered input donation across already-submitted GPU training batches.

The pool may recycle storage once backward/step have been enqueued and a device
event orders their completion before the next fill. Host retirement need not
have happened. Unsubmitted readers and CPU-DMA scatter paths use private slots.
"""
import torch

class InputPool:
    def __init__(self,width):
        self.width=width;self.capacity=0;self.buffer=None;self.owner=None;self.released=None
    def acquire(self,task,n,stream):
        if task.rho or (self.owner is not None and self.released is None):return None
        if self.released is not None:stream.wait_event(self.released)
        if n>self.capacity:
            self.capacity=(n+16383)//16384*16384
            self.buffer=torch.empty((self.capacity,self.width),dtype=torch.float32,device='cuda')
        self.owner=task;self.released=None
        task.record.update(input_pool=True,input_pool_capacity=self.capacity)
        # A fresh view receives its own Python ownership token. The storage and
        # version counter are shared; no mutation occurs before prior backward.
        return self.buffer[:n]
    def release(self,task):
        if self.owner is task:
            done=torch.cuda.Event();done.record();self.released=done
    def reset(self):
        torch.cuda.synchronize();self.owner=None;self.released=None
