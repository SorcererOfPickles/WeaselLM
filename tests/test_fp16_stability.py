"""FP16 stability regressions for the Unchunk / RMSNorm zero-row singularity (RC1).

Reported bug: a PHOTON model under ``torch.autocast(fp16)`` produced a **finite step-1
loss but a NaN ``grad_norm``**.  Measured root cause (RTX 4070, PHOTON acceptance proxy,
bs=4/seq=256, no GradScaler -- exactly ``scripts/train_accept.py``):

* ``Unchunk`` conditions chunk 0 on an exact-zero previous-chunk vector.  That is correct
  in the forward pass, but ``RMSNorm`` computes ``rsqrt(0 + eps) == rsqrt(1e-6) == 1000``
  for an exact-zero row, so its backward asks for a 1000x gradient gain.
* fp16's finite ceiling is 65,504.  Measured inside ``unchunk1.ar_norm``: incoming
  ``|grad| = 162.4`` becomes ``|grad| = 65,312`` (251/3072 elements already ``inf``); the
  poison then reaches every parameter above it and step-1 ``grad_norm`` is NaN.
* The *padded* row inside ``Unchunk.in_norm`` is dropped by ``F.pad``'s backward and cannot
  NaN a no-scaler run on its own (it needs a GradScaler large enough to make the norm
  weight's ``0 * inf`` term NaN).  The fatal rows are the zero chunk-0 rows that reach the
  next RMSNorm (``unchunk1.ar_norm``, ``unchunk1_norm``).  Same singularity, real rows.

Two minimal fixes are guarded here, both bit-identical outside fp16:

1. ``Unchunk`` re-attaches an exact-zero row *after* ``self.in_norm``.  The padded row
   normalises to 0 anyway, so every forward value is unchanged, while the singular gain no
   longer has a gradient path (the padded row's gradient was already dropped by ``F.pad``
   for the input and was exactly 0 for the norm weight).
2. ``RMSNorm`` caps the gain at 10 **in fp16 only** (``eps`` floor of 1e-2).  This is a
   no-op for normal rows (RMS >~ 0.1 => gain < 10) and fp32/bf16 execute the original
   expression, so their logits *and* every parameter gradient stay bit-identical.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets import build_photon_mod_loop_preset, build_photon_preset

#: Emitted form of the fp16 gain guard (``weasellm/compiler/codegen.py::_PREAMBLE``).
FIXED_GAIN = """        gain = torch.rsqrt(norm + self.eps)
        if x.dtype == torch.float16:
            gain = gain.clamp(max=self._FP16_MAX_GAIN)
        return (xf * gain * self.weight.float()).to(x.dtype)"""
#: The pre-fix body; reversing the two edits below yields the reference model.
UNFIXED_GAIN = """        return (xf * torch.rsqrt(norm + self.eps) * self.weight.float()).to(x.dtype)"""

#: Emitted form of the Unchunk padding fix.
FIXED_COND = """        x_cond = self.in_norm(F.pad(x[:, :-1, :], (0, 0, 1, 0)))
        x_cond = torch.cat((torch.zeros_like(x_cond[:, :1]), x_cond[:, 1:]), dim=1)"""
UNFIXED_COND = """        x_cond = self.in_norm(F.pad(x[:, :-1, :], (0, 0, 1, 0)))"""

#: ``scripts/run_training_acceptance.py::PHOTON_PROXY`` -- the configuration the bug was
#: reported on (77.5 M params).  The wind-tunnel default proxy (256d) is too small to make
#: fp16 overflow, so the CUDA regression must use the acceptance size to be meaningful.
ACCEPT_PHOTON_PROXY = {
    "d_model": 768,
    "n_heads": 12,
    "n_kv_heads": 4,
    "vocab_size": 512,
    "layer_ratio": 0.25,
}

PRESETS = {"photon": build_photon_preset, "photon_mod_loop": build_photon_mod_loop_preset}

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 autocast is a CUDA path")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _generated_source(preset: str, accept_proxy: bool = False) -> tuple[str, str, int]:
    """Return (pre-fix source, post-fix source, vocab_size) for a preset's proxy model."""
    bp = PRESETS[preset]()
    if accept_proxy:
        for field, value in ACCEPT_PHOTON_PROXY.items():
            setattr(bp.global_config.proxy_scale, field, value)
    proxy_bp = build_proxy_blueprint(bp)
    resolved = resolve_blueprint(proxy_bp, proxy=False)
    dag = analyze_dag(resolved.blueprint)
    errors = [d.message for d in dag.diagnostics if d.level == "error"]
    assert not errors, errors
    fixed = generate_pytorch(resolved.blueprint, dag).model_py
    assert fixed.count(FIXED_GAIN) == 1, "RMSNorm fp16 gain guard is missing from codegen"
    assert fixed.count(FIXED_COND) == 1, "Unchunk zero-row fix is missing from codegen"
    unfixed = fixed.replace(FIXED_GAIN, UNFIXED_GAIN).replace(FIXED_COND, UNFIXED_COND)
    assert UNFIXED_GAIN in unfixed and UNFIXED_COND in unfixed
    return unfixed, fixed, proxy_bp.global_config.vocab_size


def _load(source: str, tmp_path: Path, name: str) -> Any:
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"fp16_stab_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pair(preset: str, tmp_path: Path, dtype: torch.dtype, tag: str):
    """Two models (pre-fix, post-fix) holding the *same* weights in the given dtype."""
    unfixed_src, fixed_src, vocab = _generated_source(preset)
    old_mod = _load(unfixed_src, tmp_path, f"{tag}_old")
    new_mod = _load(fixed_src, tmp_path, f"{tag}_new")
    torch.manual_seed(0)
    old = old_mod.WeaselLMModel().to(dtype=dtype)
    torch.manual_seed(0)
    new = new_mod.WeaselLMModel().to(dtype=dtype)
    new.load_state_dict(old.state_dict())
    return old, new, vocab


def _bitwise_grads_equal(old: torch.nn.Module, new: torch.nn.Module) -> None:
    old_grads = dict(old.named_parameters())
    new_grads = dict(new.named_parameters())
    assert old_grads.keys() == new_grads.keys()
    for name, p_old in old_grads.items():
        p_new = new_grads[name]
        assert (p_old.grad is None) == (p_new.grad is None), name
        if p_old.grad is None:
            continue
        assert torch.equal(p_old.grad, p_new.grad), (
            f"fp32/bf16 gradient of {name} changed: "
            f"max|delta|={(p_old.grad.float() - p_new.grad.float()).abs().max().item():.3e}"
        )


# ---------------------------------------------------------------------------
# (a) fp16 autocast forward+backward must stay finite (CUDA)
# ---------------------------------------------------------------------------
@requires_cuda
def test_photon_fp16_autocast_forward_backward_has_no_nan(tmp_path: Path) -> None:
    """The reported failure: PHOTON fp16, finite loss but NaN grad_norm at step 1."""
    _, fixed_src, vocab = _generated_source("photon", accept_proxy=True)
    mod = _load(fixed_src, tmp_path, "photon_fp16_fixed")
    torch.manual_seed(42)
    model = mod.WeaselLMModel().cuda().train()
    torch.manual_seed(1234)
    ids = torch.randint(0, vocab, (4, 256), device="cuda")

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits, loss, _aux = model(ids, labels=ids)
    loss.backward()

    assert torch.isfinite(logits).all(), "fp16 logits contain NaN/Inf"
    assert torch.isfinite(loss).all() and torch.isfinite(loss).item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert torch.isfinite(grad_norm).item(), f"step-1 grad_norm is {grad_norm.item()}"
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), f"non-finite fp16 gradient in {name}"


# ---------------------------------------------------------------------------
# (b) fp32 / bf16 must be bit-identical to the pre-fix build
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", ["photon", "photon_mod_loop"])
@pytest.mark.parametrize("seq_len", [64, 192])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fp32_bf16_logits_and_gradients_are_bit_identical(
    preset: str, seq_len: int, dtype: torch.dtype, tmp_path: Path
) -> None:
    old, new, vocab = _pair(preset, tmp_path, dtype, f"{preset}_{seq_len}_{dtype}")
    old.train()
    new.train()
    torch.manual_seed(1234)
    ids = torch.randint(0, vocab, (2, seq_len))

    logits_old, loss_old, _ = old(ids, labels=ids)
    logits_new, loss_new, _ = new(ids, labels=ids)
    assert torch.equal(logits_old, logits_new), (
        f"{preset} seq={seq_len} {dtype}: max|delta logits| = "
        f"{(logits_old.float() - logits_new.float()).abs().max().item():.3e}"
    )
    assert torch.equal(loss_old, loss_new)

    loss_old.backward()
    loss_new.backward()
    _bitwise_grads_equal(old, new)


# ---------------------------------------------------------------------------
# (c) the clamp is inert for normal rows, and it is what saves the zero row
# ---------------------------------------------------------------------------
def test_fp16_gain_clamp_is_inert_for_normal_rows(tmp_path: Path) -> None:
    """RMS ~ 1 => gain < 10: the fp16 clamp must be a bit-exact no-op there."""
    _, fixed_src, _ = _generated_source("photon")
    mod = _load(fixed_src, tmp_path, "norm_inert")
    assert mod.RMSNorm._FP16_MAX_GAIN == 10.0

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        norm = mod.RMSNorm(64).to(dtype=dtype)
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(0.5, 1.5, 64).to(dtype=dtype))
        torch.manual_seed(7)
        x = torch.randn(2, 4, 64).to(dtype=dtype).requires_grad_(True)
        rms = x.float().pow(2).mean(-1).sqrt()
        assert rms.min().item() > 0.1, "test input is not a normal-RMS input"

        out = norm(x)
        xf = x.float()
        reference = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight.float()).to(dtype)
        assert torch.equal(out, reference), (
            f"{dtype}: clamp changed a normal-RMS row (max|delta|="
            f"{(out.float() - reference.float()).abs().max().item():.3e})"
        )
        if dtype is not torch.float16:
            continue

        grad = torch.full_like(out, 0.75)
        x_grad, w_grad = torch.autograd.grad(out, (x, norm.weight), grad)
        ref_x, ref_w = torch.autograd.grad(reference, (x, norm.weight), grad)
        assert torch.equal(x_grad, ref_x)
        assert torch.equal(w_grad, ref_w)


def test_fp16_zero_row_gradient_is_finite_and_capped(tmp_path: Path) -> None:
    """An exact-zero conditioning row: 1000x (inf) without the guard, 10x (finite) with it."""
    _, fixed_src, _ = _generated_source("photon")
    mod = _load(fixed_src, tmp_path, "norm_zero_row")
    upstream = 93.56  # the reported upstream gradient magnitude

    x = torch.zeros(1, 1, 64, dtype=torch.float16, requires_grad=True)
    norm = mod.RMSNorm(64).to(dtype=torch.float16)
    out = norm(x)
    assert torch.equal(out, torch.zeros_like(out)), "fp16 zero row must still normalise to exactly 0"
    (x_grad,) = torch.autograd.grad(out, (x,), torch.full_like(out, upstream))
    assert torch.isfinite(x_grad).all(), f"fp16 zero-row gradient is {x_grad.abs().max().item()}"
    assert x_grad.abs().max().item() == pytest.approx(upstream * norm._FP16_MAX_GAIN, rel=1e-3)

    # Falsifiability: the pre-fix formula overflows fp16 at the same upstream gradient.
    # The input must be fp16 so the fp32 gain is cast back into fp16, exactly like the module.
    raw_x = x.detach().clone().requires_grad_(True)
    raw = (raw_x.float() * torch.rsqrt(raw_x.float().pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight.float()).to(torch.float16)
    (raw_grad,) = torch.autograd.grad(raw, (raw_x,), torch.full_like(raw, upstream))
    assert not torch.isfinite(raw_grad).all(), "expected the unguarded formula to overflow fp16"


# ---------------------------------------------------------------------------
# (d) the Unchunk change: forward bit-identical, padded-row gradient path cut
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("intra_chunk_ar", [False, True], ids=["plain", "intra_chunk_ar"])
def test_unchunk_padded_row_gradient_path_is_cut_without_changing_math(
    intra_chunk_ar: bool, tmp_path: Path
) -> None:
    _, fixed_src, _ = _generated_source("photon")
    mod = _load(fixed_src, tmp_path, f"unchunk_{intra_chunk_ar}")

    class UnfixedUnchunk(mod.Unchunk):
        def forward(self, x, orig_len=None):  # type: ignore[override]
            bsz, seq_c, _ = x.shape
            x_cond = self.in_norm(F.pad(x[:, :-1, :], (0, 0, 1, 0)))
            if self.method == "linear_split":
                y = self.proj(x_cond).view(bsz, seq_c, self.chunk_size, self.out_dim)
            else:
                y = self.proj(x_cond).unsqueeze(2).expand(-1, -1, self.chunk_size, -1)
            if self.intra_chunk_ar:
                hd = self.out_dim // self.ar_heads
                xs = []
                for j in range(self.chunk_size):
                    base_j = y[:, :, j, :]
                    if j > 0:
                        prev = torch.stack(xs, dim=2)
                        q_j = self.ar_qkv(self.ar_norm(base_j)).chunk(3, dim=-1)[0]
                        q_j = q_j.view(bsz * seq_c, 1, self.ar_heads, hd).transpose(1, 2)
                        k_p, v_p = self.ar_qkv(self.ar_norm(prev)).chunk(3, dim=-1)[1:]
                        k_p = k_p.view(bsz * seq_c, j, self.ar_heads, hd).transpose(1, 2)
                        v_p = v_p.view(bsz * seq_c, j, self.ar_heads, hd).transpose(1, 2)
                        ctx_j = F.scaled_dot_product_attention(q_j, k_p, v_p).transpose(1, 2).reshape(bsz, seq_c, self.out_dim)
                        base_j = base_j + self.ar_o(ctx_j)
                    xs.append(base_j)
                y = torch.stack(xs, dim=2)
            out = y.reshape(bsz, seq_c * self.chunk_size, self.out_dim)
            return out[:, :orig_len, :] if orig_len is not None else out

    def build(cls):
        torch.manual_seed(0)
        layer = cls(chunk_size=4, method="linear_split", in_dim=16, out_dim=16, intra_chunk_ar=intra_chunk_ar)
        return layer

    old = build(UnfixedUnchunk)
    new = build(mod.Unchunk)
    new.load_state_dict(old.state_dict())

    # Capture the gradient that actually reaches the exact-zero padded row inside in_norm:
    # that is where rsqrt(0 + 1e-6) == 1000 lives.  F.pad then drops the row for x.grad, so
    # x.grad alone can never show the spike.
    captured: dict[str, torch.Tensor] = {}

    def capture(tag: str):
        def hook(_module, grad_input, _grad_output):
            captured[tag] = grad_input[0].detach().clone()
        return hook

    old.in_norm.register_full_backward_hook(capture("old"))
    new.in_norm.register_full_backward_hook(capture("new"))

    torch.manual_seed(3)
    x_old = torch.randn(2, 8, 16, requires_grad=True)
    x_new = x_old.detach().clone().requires_grad_(True)
    out_old = old(x_old, orig_len=32)
    out_new = new(x_new, orig_len=32)
    assert torch.equal(out_old, out_new), "Unchunk forward changed"

    up = torch.randn_like(out_old)
    out_old.backward(up)
    out_new.backward(up)
    _bitwise_grads_equal(old, new)
    # The padded row's gradient is dropped by F.pad in both builds, so x.grad is unaffected.
    assert torch.equal(x_old.grad, x_new.grad)

    # Old build: the padded row's gradient is amplified by exactly rsqrt(1e-6) == 1000x
    # (RMSNorm weight is initialised to ones).  Fixed build: the singular path is cut.
    if not intra_chunk_ar:
        chunk_grad = up.reshape(x_old.shape[0], 8, 4 * 16) @ old.proj.weight  # dL/d x_cond
        torch.testing.assert_close(
            captured["old"][:, 0], 1000.0 * chunk_grad[:, 0], rtol=1e-5, atol=0.0
        )
    assert captured["old"][:, 0].abs().max().item() > 0.0
    assert torch.equal(captured["new"][:, 0], torch.zeros_like(captured["new"][:, 0]))
    assert torch.equal(captured["old"][:, 1:], captured["new"][:, 1:])


# ---------------------------------------------------------------------------
# (e) CPU-checkable fp16 smoke: generated model forward+backward in fp16 autocast
# ---------------------------------------------------------------------------
def test_photon_fp16_autocast_cpu_smoke(tmp_path: Path) -> None:
    """CPU autocast(fp16) does not overflow like CUDA, but the fp16 code path must be clean."""
    _, fixed_src, vocab = _generated_source("photon")
    mod = _load(fixed_src, tmp_path, "photon_fp16_cpu")
    torch.manual_seed(42)
    model = mod.WeaselLMModel()
    torch.manual_seed(1234)
    ids = torch.randint(0, vocab, (2, 64))
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        logits, loss, _ = model(ids, labels=ids)
    loss.backward()
    assert torch.isfinite(loss).item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert torch.isfinite(grad_norm).item()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
