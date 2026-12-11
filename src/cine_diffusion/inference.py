"""Sampler and precision options shared by the CineMRI inference scripts."""

import torch

SAMPLERS = {"ddpm": "DDPM", "ddim": "DDIM"}
PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def build_sampler(config, sampler="ddpm"):
    """MCVD sampler_fn for ``sampler``, independent of config.model.version.

    DDIM reuses the DDPM-trained weights and noise schedule; only the update
    rule differs. MCVD picks the sampler from config.model.version, but its
    init_samples crashes for anything but DDPM/SMLD (it reads ``self.version``),
    so the version is switched only while the sampler is built.
    """
    from load_model_from_ckpt import get_sampler

    saved = config.model.version
    config.model.version = SAMPLERS[sampler]
    try:
        return get_sampler(config)
    finally:
        config.model.version = saved


class AutocastScorenet(torch.nn.Module):
    """Runs the score network under autocast and returns fp32.

    Only the network goes to reduced precision: the sampler's update arithmetic
    multiplies by 0-dim fp32 schedule tensors, which would not promote a bf16
    x_mod back to fp32, so the error would accumulate over the steps.
    ``module`` is the bare network, which is where the samplers look up
    alphas/betas.
    """

    def __init__(self, scorenet, dtype):
        super().__init__()
        self.scorenet = scorenet
        self.dtype = dtype

    @property
    def module(self):
        return self.scorenet.module if hasattr(self.scorenet, "module") else self.scorenet

    def forward(self, *args, **kwargs):
        with torch.autocast("cuda", dtype=self.dtype):
            out = self.scorenet(*args, **kwargs)
        return out.float()


def _fp32_upfirdn2d():
    """Make MCVD's up/downsampling run its custom CUDA op in fp32.

    The JIT-compiled upfirdn2d kernel has no bf16 implementation and requires
    input and filter to share a dtype, while the filter is always built as fp32.
    The op is cheap, so it runs in fp32 and its output goes back to the input's
    dtype for the next autocast layer.
    """
    import models.better.up_or_down_sampling as uds

    if getattr(uds.upfirdn2d, "_fp32", False):
        return
    op = uds.upfirdn2d

    def upfirdn2d(input, kernel, *args, **kwargs):
        with torch.autocast("cuda", enabled=False):
            return op(input.float(), kernel.float(), *args, **kwargs).to(input.dtype)

    upfirdn2d._fp32 = True
    uds.upfirdn2d = upfirdn2d


def with_precision(scorenet, precision="fp32"):
    dtype = PRECISIONS[precision]
    if dtype is None:
        return scorenet
    _fp32_upfirdn2d()
    return AutocastScorenet(scorenet, dtype)
