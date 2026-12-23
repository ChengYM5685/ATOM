# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8 Mono's Quark delta program (GDN + MoE) with ATOM's own MXFP4 experts read in place
(``moe.MXFP4_ATOM``, ``weights.native_experts``: intermediate unpadded, gate-then-up halves) builds for every served
verify batch through the startup resource gate, with no more VGPR spill or scratch than with Mono's own interleaved
copy, and binds the experts in ATOM's layout. Compiles on CPU (gfx950 AOT); the addressing the kernel reads them
through (``aiter_moe.expert_address``) is tested on CPU in tests/test_qwen38_mono.py."""

from types import SimpleNamespace

import pytest
import torch

from atom.models.qwen38.mono.config import BATCHES, SPEC
from atom.models.qwen38.mono.families import QUARK
from atom.models.qwen38.mono.kernels import dual, recipe
from atom.models.qwen38.mono.kernels.blocks import moe_line
from atom.models.qwen38.mono.kernels.blocks.moe import MXFP4, MXFP4_ATOM
from atom.models.qwen38.mono.kernels.compile import (
    ResourceError,
    compile_traced,
    gate,
    resources,
)
from atom.models.qwen38.mono.kernels.emit import build
from atom.models.qwen38.mono.kernels.geometry import G
from atom.models.qwen38.mono.kernels.program import Scenario, plan

# The CPU (gfx950 AOT) build of delta B4 spills 1 VGPR to 8 B of scratch under some toolchains, with either layout
# (tests/compile_only/models/test_qwen38_mono_fp8_build.py); the startup gate on the device passes it
_CPU_AOT_SPILLS = {4}


def _build(batch, native):
    blocks, prog = recipe.compose_layer(
        "delta",
        Scenario(batch, SPEC),
        geo=G,
        table_width=4096,
        family=QUARK,
        replay=16,
        experts=MXFP4_ATOM if native else MXFP4,
    )
    plan(prog)
    launcher = build(prog)
    compile_traced(launcher, prog)
    every = resources(launcher, prog.target.arch)
    problems = []
    for res in every:
        try:
            gate(res, prog.target.lds_bytes, sgpr_spill_ok=prog.sgpr_spill_ok)
        except ResourceError as e:
            problems.append(str(e))
    line = [b for b in blocks if isinstance(b, moe_line.LineMoE)]
    return every, problems, line


@pytest.mark.parametrize("batch", BATCHES)
def test_atoms_own_experts_build_with_no_more_spill_than_the_copy(
    batch, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(dual, "available", lambda device=None: True)
    nat, nat_problems, lines = _build(batch, True)
    own, own_problems, _ = _build(batch, False)
    if batch in _CPU_AOT_SPILLS:
        assert nat_problems == own_problems
    else:
        assert not nat_problems and not own_problems
    for a, b in zip(nat, own, strict=True):
        assert a["vgpr_spill"] <= b["vgpr_spill"] and a["scratch"] <= b["scratch"]
    # the in-place build binds ATOM's layout: gate-then-up halves, intermediate and down K unpadded
    assert lines
    for line in lines:
        assert line.w13.split == G.moe.inter and line.w13.n_stored == 2 * G.moe.inter
        assert not line.w2.split and line.w2.k_stored == G.moe.inter


@pytest.mark.parametrize("native", [False, True])
def test_kernels_compose_every_program_for_their_expert_format(
    native, tmp_path, monkeypatch
):
    # the real ``Kernels.kernel``, the one the runner's programs come from (the runner wiring tests stand in for
    # ``Kernels``): its expert format must reach ``compose_layer``, else the in-place experts are bound to programs
    # planned for Mono's padded, interleaved copy
    from atom.models.qwen38.mono import runner

    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(dual, "available", lambda device=None: True)
    composed = []

    class LayerKernel:  # (no launch: the composed blocks only)
        def __init__(self, program, blocks):
            composed.append(blocks)
            self.kernel = SimpleNamespace(buffers=lambda device: None)

    monkeypatch.setattr(runner, "LayerKernel", LayerKernel)
    # (no device here: nothing captures)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernels = runner.Kernels(
        "Qwen mono",
        ("delta",),
        G,
        device="cpu",
        replay=16,
        family=QUARK,
        experts=MXFP4_ATOM if native else MXFP4,
    )
    kernels.kernel("delta", BATCHES[0], SPEC, 4096)
    (blocks,) = composed
    lines = [b for b in blocks if isinstance(b, moe_line.LineMoE)]
    assert lines
    for line in lines:
        if native:
            assert (
                line.w13.split == G.moe.inter and line.w13.n_stored == 2 * G.moe.inter
            )
            assert line.w2.k_stored == G.moe.inter
        else:
            assert not line.w13.split and line.w13.n_stored > 2 * G.moe.inter
