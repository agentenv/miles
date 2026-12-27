"""Exercise both the eager fallback and the actual mHC Triton programs on CPU."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from miles.kernels.hyper_connection import mhc


def _inputs(s, b, d, dtype):
    rng = torch.Generator().manual_seed(410)

    def values(*shape, dt=dtype):
        # Small dyadic inputs make even the differently ordered reductions exact.
        return (torch.randint(-2, 3, (*shape, 2), generator=rng).to(dt) / 4)[..., 0]

    return (
        values(s, b, d),
        values(s, b, 4, d),
        values(s, b, 4, 4, dt=torch.float32),
        values(s, b, 4, dt=torch.float32),
        values(s, b, 4, dt=torch.float32),
    )


def _compare(inputs, fn):
    seen = []

    def checked(*args):
        seen.append(torch.is_grad_enabled())
        return fn(*args)

    def run(recompute):
        x, r, h, post, pre = leaves = [t.detach().requires_grad_() for t in inputs]
        if recompute:
            y = checkpoint(checked, *leaves, use_reentrant=True)
        else:
            mixed = torch.einsum("sbij,sbid->sbjd", h.float(), r.float())
            residual = (mixed + x.float().unsqueeze(2) * post.float().unsqueeze(-1)).to(r.dtype)
            y = (pre.float().unsqueeze(-1) * residual.float()).sum(2).to(x.dtype)
        assert y.shape == x.shape and y.dtype == x.dtype
        y.sum().backward()
        return [y, *(t.grad for t in leaves)]

    for actual, expected in zip(run(True), run(False), strict=True):
        assert torch.equal(actual, expected)
    assert seen == [False, True]


@pytest.mark.parametrize("s,b,d", [(0, 1, 7), (3, 1, 5120), (5, 2, 17)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_hc_default_and_eager_fallback(monkeypatch, s, b, d, dtype):
    from miles_plugins.models.deepseek_v4_1 import deepseek_v4_1 as model

    assert model.HC_FUSED == (os.environ.get("MILES_DSV41_HC_FUSED", "1") == "1")
    inputs = _inputs(s, b, d, dtype)
    assert torch.equal(model.v41_aggregate(inputs[1], None, 4), inputs[1][:, :, 0])

    def forward(x, r, h, post, pre):
        mixed = model.V41HyperConnection.fused_h_res_h_post_bda(
            SimpleNamespace(n=4), h, r, post, (x, None), 0, True, False
        )
        return model.v41_aggregate(mixed, pre, 4)

    for enabled in (True, False):
        monkeypatch.setattr(model, "HC_FUSED", enabled)
        _compare(inputs, forward)


def test_triton_interpreter():
    # Triton reads this flag at import. Isolate it from other tests' JIT settings.
    subprocess.run(
        [sys.executable, "-m", "tests.fast.miles_plugins.models.deepseek_v4_1.test_mhc_checkpoint"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
    )


if __name__ == "__main__":

    def fused(x, r, h, post, pre):
        y = mhc._HCMix.apply(x, r.flatten(2), h, post, 4)
        return mhc._Aggregate.apply(y, pre, 4)

    for dtype in (torch.float32, torch.bfloat16):
        _compare(_inputs(2, 1, 1031, dtype), fused)
