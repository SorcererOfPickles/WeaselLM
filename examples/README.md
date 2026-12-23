# Examples

Ready-made `.loom` projects for the four official RC1 presets.

| File | Preset | Parameters |
|---|---|---|
| [`llama.loom`](llama.loom) | `llama` | 208,978,944 |
| [`looped.loom`](looped.loom) | `looped` (Repeat 16 independent layers + Loop controller ×2; `Loop.state -> Repeat.x` feedback; Loop-owned `share_attention`/`share_ffn`/`share_norm` default ON across the 2 passes) | 208,978,944 |
| [`selectively_tied.loom`](selectively_tied.loom) | `selectively_tied` | 51,652,608 |
| [`photon_mod_loop.loom`](photon_mod_loop.loom) | `photon_mod_loop` | 180,731,904 |

Open one with `文件 → 打开工程 (.loom)…  [Ctrl+O]`, or headless:

```bash
weasellm build llama --out my_export
```

`minimal_train.py` is a 40-line, dependency-light training loop you can copy into your
own project. It does not import WeaselLM.
