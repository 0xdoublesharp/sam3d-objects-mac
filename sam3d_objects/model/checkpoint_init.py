"""Avoid filling large CPU parameters that a strict SAM checkpoint replaces."""
from contextvars import ContextVar

import torch


_loading = ContextVar("sam_strict_init", default=False)


def constructing_checkpoint_model():
    return _loading.get()


class CheckpointInit(torch.overrides.TorchFunctionMode):
    """Limit the optimization to the calling thread during model construction."""

    def __enter__(self):
        super().__enter__()
        self.token = _loading.set(True)
        return self

    def __exit__(self, *args):
        _loading.reset(self.token)
        return super().__exit__(*args)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Preserve initialization of buffers, small parameters and non-CPU tensors.
        param = args[0] if args else kwargs.get("tensor")
        if (func in (torch.nn.init.kaiming_uniform_, torch.nn.init.xavier_uniform_,
                     torch.nn.init.trunc_normal_, torch.nn.init.normal_,
                     torch.Tensor.uniform_, torch.Tensor.normal_)
                and isinstance(param, torch.nn.Parameter) and param.device.type == "cpu"
                and param.numel() >= 65536):
            # Some constructors inspect temporary values before loading weights.
            with torch.no_grad():
                return param.zero_()
        return func(*args, **kwargs)
