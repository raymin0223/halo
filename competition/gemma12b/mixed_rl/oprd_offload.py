"""Store a shared recurrent checkpoint input once while replaying one long student call."""

import weakref
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(slots=True)
class _Saved:
    device: torch.device
    host: torch.Tensor
    remaining: int = 1
    restored: torch.Tensor | None = None

    def unpack(self):
        value = self.restored if self.restored is not None else self.host.to(self.device)
        self.remaining -= 1
        # Checkpointed layers of one pass consume the same immutable B and C messages consecutively.
        # Release the restored device copy immediately after the last recorded use.
        self.restored = value if self.remaining > 0 else None
        return value


@contextmanager
def offload_replay_checkpoints():
    seen = {}

    def pack(tensor):
        # B/C messages are [batch, sequence, hidden] FP32. Other activations are single-use
        # or small. A weak key and version check avoid aliasing a reused Python id or a new value.
        message = tensor.ndim == 3 and tensor.dtype == torch.float32
        if message:
            previous = seen.get(id(tensor))
            if previous and previous[0]() is tensor and previous[1] == tensor._version:
                previous[2].remaining += 1
                return previous[2]
        saved = _Saved(tensor.device, tensor.detach().cpu())
        if message:
            seen[id(tensor)] = weakref.ref(tensor), tensor._version, saved
        return saved

    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, _Saved.unpack):
            yield
    finally:
        # Autograd owns each saved handle until its backward. Drop the forward lookup right away.
        seen.clear()
