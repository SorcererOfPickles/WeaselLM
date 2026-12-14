"""Version check: a fresh export must embed the *current* Attention runtime.

The three reviewer-exported ``model.py`` files still contained the pre-46b6e08 Attention
class (no ``mechanism``/``attn_mode`` parameter, no capability guard, no chunked linear
scan).  Evidence that this was **stale files, not an unsynced template**:

* those files are all under ``build/`` (git-ignored local artifacts) and their mtimes
  predate both ``weasellm/compiler/codegen.py`` and commit 46b6e08;
* the current codegen emits ``mechanism=<...>`` and ``attn_mode=<...>`` plus the
  ``_ALLOWED_ATTENTION_*`` guards (this module's assertions);
* re-exporting the same blueprints produces sources containing those markers.

The tests below pin the markers, so a template regression cannot silently ship an old
runtime again.
"""

from __future__ import annotations

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets.llama import build_llama_preset


def _artifacts(blueprint):
    resolved = resolve_blueprint(blueprint)
    return generate_pytorch(resolved.blueprint, analyze_dag(resolved.blueprint))


def test_fresh_export_contains_the_current_attention_runtime() -> None:
    for art in (_artifacts(build_llama_preset()), _artifacts(build_proxy_blueprint(build_llama_preset()))):
        source = art.model_py
        markers = [
            "class Attention(nn.Module):",
            'mechanism: str = "sdpa"',
            'attn_mode: str = "self"',
            "_ALLOWED_ATTENTION_MECHANISM",
            "_ALLOWED_ATTENTION_ATTN_MODE",
            '_require_supported("Attention", "mechanism"',
            "mechanism=",  # the emitted init line names it
            "attn_mode=",
            "is_causal = mask_type",  # non-causal masks are labelled
            "_causal_linear_attention",  # the chunked linear scan kernel
            "_LINEAR_ATTN_CHUNK",
        ]
        missing = [marker for marker in markers if marker not in source]
        assert not missing, f"a fresh export is missing the current runtime: {missing}"


def test_fresh_export_marks_the_linear_mechanism_explicitly() -> None:
    bp = build_llama_preset()
    for node in bp.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params["mechanism"] = "linear"
    art = _artifacts(bp)
    source = art.model_py
    assert "mechanism='linear'" in source
    assert "_causal_linear_attention(q, k, v)" in source
    # The linear implementation refuses settings it does not honour, in the emitted code.
    assert "does not implement mask_type=" in source
    assert "does not implement attn_mode=" in source


def test_fresh_export_contains_the_fixed_mod_and_moe_runtime() -> None:
    """The other two P0/P1 runtime fixes must be in every fresh bundle too."""
    source = _artifacts(build_llama_preset()).model_py
    assert "routing_mode: str = \"causal_threshold\"" in source
    assert "INFERENCE-ONLY" in source
    assert "if self.top_k > 1:" in source
    assert "_validate_num_loops(num_loops)" in source
    assert "MAX_NUM_LOOPS = 1024" in source
    assert "_MOD_TOKEN_CHUNK = 32" in source
