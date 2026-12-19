"""Shared ordered runtime plus complete validation, with no optimizer updates."""
from collections import deque
import time
import torch
from thesisgnn.runtime.base import Runtime as BaseRuntime


class Runtime(BaseRuntime):
    def _publish(self, pack):
        host = pack.task.refs[0]
        if host is not None:
            for block, (row, col, _, size) in zip(pack.blocks, host[1]):
                block._compute_host_csc = (row, col, size)
        return super()._publish(pack)

    @torch.no_grad()
    def evaluate(self, model, roots, epoch=1000):
        if self.inflight or self.ready or self.host:
            raise RuntimeError('Training must retire before evaluation')
        was_training = model.training
        model.eval()
        batches = list(roots.split(self.batch_size))
        self.epoch_batches = len(batches)
        with self.cv: self.next_prepare = 0
        self.quota, self.generation = .5, 0
        self._set_cores(14)
        torch.cuda.synchronize(); start = time.monotonic()
        pending = deque(); dispatched = 0; losses = []; correct = []; count = 0
        predictions = []
        def fill():
            nonlocal dispatched
            while dispatched < len(batches) and len(self.inflight) < self.lookahead:
                self._dispatch(dispatched, batches[dispatched], 0, 0, epoch)
                dispatched += 1
        def retire():
            nonlocal count
            pack, loss, accuracy, prediction, done = pending.popleft()
            done.synchronize()
            losses.append(float(loss)); correct.append(int(accuracy)); count += pack.y.numel()
            predictions.extend(prediction.cpu().tolist())
            with self.cv: del self.inflight[pack.index]
            self.free_slots.put(pack.task.slot)
            fill()
        fill()
        for index in range(len(batches)):
            if len(pending) >= self.train_ahead: retire()
            pack = self._get(index)
            torch.cuda.current_stream().wait_event(pack.ready)
            output = model(pack.blocks, pack.x)
            loss = torch.nn.functional.cross_entropy(output, pack.y, reduction='sum')
            prediction = output.argmax(-1)
            accuracy = (prediction == pack.y).sum()
            done = torch.cuda.Event(); done.record()
            pending.append((pack, loss, accuracy, prediction, done))
        while pending: retire()
        torch.cuda.synchronize()
        if self.inflight or self.ready or self.host or count != roots.numel():
            raise RuntimeError('Incomplete validation work')
        model.train(was_training)
        return dict(nodes=count, loss=sum(losses)/count, accuracy=sum(correct)/count,
                    predictions=predictions, seconds=time.monotonic()-start,
                    scope='complete official validation split, sampled neighborhoods',
                    sampling_action=0, sampling_epoch=epoch)
