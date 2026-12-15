# Minimal training pipeline: export -> pretrain -> SFT -> generate

**Status: PASS** (CPU, primary runtime, tiny model). This is a **plumbing acceptance
test, not a quality benchmark**: the model is a 32,864-parameter llama preset, the
corpus is a generated 1.5 KB fixture, and SFT deliberately overfits four chat
samples until greedy generation reproduces one assistant answer. It demonstrates
that the exported release package supports
`export -> pretrain (checkpoint) -> SFT (same checkpoint, masked labels) ->
generate (new process, same tokenizer)`.

Reproduce everything with one command (from the repository root):

```powershell
$env:PYTHONPATH = "C:\Users\Zian Xu\Documents\deepseek-harness\llm\archloom-src\.deps;C:\Users\Zian Xu\Documents\deepseek-harness\llm\archloom-src\archloom"
& "C:\Users\Zian Xu\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" scripts/minimal_training_pipeline.py --out build/minimal_training_pipeline --overwrite
```

That script creates the corpus/tokenizer/chat files, does the flat project export
and invokes the three commands below in fresh subprocesses (the generation command
twice). Machine-readable evidence: [MINIMAL_TRAINING_PIPELINE_RESULT.json](MINIMAL_TRAINING_PIPELINE_RESULT.json).
The full command logs and checkpoints live under `build/minimal_training_pipeline/`
(git-ignored, recreated by the script):
`logs/pretrain.log`, `logs/sft.log`, `logs/generate_run1.log`,
`logs/generate_run2.log`, `checkpoints/pretrain.pt`, `checkpoints/sft.pt`,
`generate_run1.json`, `generate_run2.json`, `result.json`.

## 1. The exact three release-package commands

Run from the repository root. `$PY` is the interpreter used for the recorded run
(`C:\Users\Zian Xu\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`); substitute your own Python on another machine. The recorded run inherited
`$env:PYTHONPATH` from the reproduction block above because the primary runtime finds
`torch` there; the exported `train.py` imports only `torch` and the standard library
(it does not import WeaselLM), so any Python environment with PyTorch works on a
release machine. The same tokenizer descriptor (`tokenizer.json`) is passed to all
three commands.

**Step 1 - pretrain from the text corpus and save a checkpoint:**

```powershell
$PY = "C:\Users\Zian Xu\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $PY build/minimal_training_pipeline/project/exports/train.py --model build/minimal_training_pipeline/project/exports/tiny_lm.py --data build/minimal_training_pipeline/corpus.txt --tokenizer build/minimal_training_pipeline/tokenizer.json --steps 60 --batch-size 4 --seq-len 32 --device cpu --seed 0 --run-id pretrain --save-checkpoint build/minimal_training_pipeline/checkpoints/pretrain.pt
```

**Step 2 - load that same checkpoint and SFT on the dialogue samples:**

```powershell
$PY = "C:\Users\Zian Xu\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $PY build/minimal_training_pipeline/project/exports/train.py --model build/minimal_training_pipeline/project/exports/tiny_lm.py --load-checkpoint build/minimal_training_pipeline/checkpoints/pretrain.pt --sft-data build/minimal_training_pipeline/chat.jsonl --tokenizer build/minimal_training_pipeline/tokenizer.json --steps 900 --batch-size 2 --seq-len 64 --device cpu --seed 0 --run-id sft --save-checkpoint build/minimal_training_pipeline/checkpoints/sft.pt
```

**Step 3 - in a new process, load the fine-tuned checkpoint + same tokenizer and
generate greedily:**

```powershell
$PY = "C:\Users\Zian Xu\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $PY build/minimal_training_pipeline/project/exports/train.py --model build/minimal_training_pipeline/project/exports/tiny_lm.py --load-checkpoint build/minimal_training_pipeline/checkpoints/sft.pt --tokenizer build/minimal_training_pipeline/tokenizer.json --generate --prompt-file build/minimal_training_pipeline/prompt.txt --seed 0 --max-new-tokens 40 --device cpu --generate-out build/minimal_training_pipeline/generate_run1.json
```

The pipeline runs step 3 twice with `--generate-out generate_run1.json` and
`generate_run2.json`; both files and both continuations are identical. The new
process reloads `checkpoints/sft.pt` and `tokenizer.json`, not any in-memory state.

## 2. Exported model, corpus and tokenizer

| item | value |
|---|---|
| project / flat export | `build/minimal_training_pipeline/project/exports/` (`tiny_lm.py`, `tiny_lm.json`, `train.py`) |
| model | tiny llama preset, proxy dims shrunk: `vocab_size=320`, `d_model=32`, `n_layers=2`, `n_heads=4`, `n_kv_heads=2`, tied embeddings, `max_seq_len=128` |
| parameters | 32,864 (sum of `p.numel()`; config depth block `unique_params` is also 32,864) |
| model file / config | `build/minimal_training_pipeline/project/exports/tiny_lm.py` / `build/minimal_training_pipeline/project/exports/tiny_lm.json` |
| corpus | `build/minimal_training_pipeline/corpus.txt`: 1486 bytes, 5 blank-line paragraphs, 60 pretrain steps; sha256 `87f187d61dbd3e30dd6db120ce4afcf57ec70fab2a056bcec0b28d3408692816` |
| tokenizer | `build/minimal_training_pipeline/tokenizer.json`: UTF-8 **byte level**, ids 0..255 = raw bytes, EOS = 256, pad = 0; model `vocab_size=320` (> 256) |
| chat data | `build/minimal_training_pipeline/chat.jsonl`: 4 JSONL samples with `messages` (`user`, `assistant`) |

**Tokenizer choice.** The tokenizer is the byte tokenizer built into the exported
`train.py` (`ByteTokenizer`) and recorded in `tokenizer.json`
(`{"type": "bytes", "byte_ids": 256, "eos_id": 256, "pad_id": 0}`). Every process
reads the descriptor and validates that contract, so pretraining, SFT and generation
use exactly the same vocabulary. One token per UTF-8 byte is deliberately simple:
it needs no BPE/vocab training and works with any export whose `vocab_size > 256`;
it is a plumbing tokenizer, not a quality tokenizer. For pretraining, the corpus is
split on blank lines and an EOS (256) is appended after each paragraph (1,466 tokens
for the 1,486-byte fixture). For SFT, the chat template is
`User: <user>\nAssistant: <assistant>\n`; prompt bytes are masked, completion bytes
plus EOS are supervised, and the remaining positions up to `seq_len` are padded with
0 and masked. The complete sequence is `User: <user>\nAssistant: <assistant>\n`:
prompt = `User: <user>\nAssistant: ` (masked), completion = `<assistant>\n`
(supervised, followed by EOS=256).

## 3. Step 1 - pretraining

Command: see section 1. Output of the recorded run:

```text
run=<repo>/build/minimal_training_pipeline/project/runs/m_619225451267/pretrain
tokenizer=bytes (byte_ids=256, eos_id=256, pad_id=0)
data=build/minimal_training_pipeline/corpus.txt tokens=1466 (blank-line paragraphs, EOS after each)
step 01 | loss=5.7644
...
step 60 | loss=4.7472
checkpoint=.../runs/m_619225451267/pretrain/checkpoint.pt
checkpoint=build/minimal_training_pipeline/checkpoints/pretrain.pt
```

- Loss: **5.7644 -> 4.7472** over 60 steps
  (batch 4, seq_len 32, AdamW lr 3e-4, seed 0, CPU).
- Checkpoint: `build/minimal_training_pipeline/checkpoints/pretrain.pt`
  (also `project/runs/m_619225451267/pretrain/checkpoint.pt`), saved as a state
  dict + config + semantics + tokenizer contract + mode/seed/loss history.
- Run record: `project/runs/m_619225451267/pretrain/run.json` (status `completed`).

All 60 pretrain per-step losses (from `result.json` / `logs/pretrain.log`):

```text
1: 5.7644, 2: 5.7408, 3: 5.7097, 4: 5.7199, 5: 5.7086, 6: 5.6813, 7: 5.6685, 8: 5.6354, 9: 5.6212, 10: 5.5951
11: 5.5896, 12: 5.5651, 13: 5.5526, 14: 5.5093, 15: 5.4832, 16: 5.4612, 17: 5.4197, 18: 5.4209, 19: 5.3772, 20: 5.3856
21: 5.3682, 22: 5.3568, 23: 5.3064, 24: 5.3087, 25: 5.3061, 26: 5.2667, 27: 5.2665, 28: 5.2432, 29: 5.2051, 30: 5.2191
31: 5.1888, 32: 5.1867, 33: 5.1526, 34: 5.1513, 35: 5.1765, 36: 5.1209, 37: 5.1545, 38: 5.1394, 39: 5.0865, 40: 5.0264
41: 5.0509, 42: 5.0096, 43: 5.0417, 44: 4.9792, 45: 4.9807, 46: 4.9433, 47: 4.9434, 48: 4.9593, 49: 4.9386, 50: 4.9217
51: 4.9529, 52: 4.8883, 53: 4.8958, 54: 4.8704, 55: 4.8483, 56: 4.8706, 57: 4.8383, 58: 4.7852, 59: 4.7811, 60: 4.7472
```

## 4. Step 2 - SFT from the pretrain checkpoint with label masking

The SFT run starts from `checkpoints/pretrain.pt` (the log prints
`loaded checkpoint=.../pretrain.pt`), uses the same tokenizer descriptor, and sees
four JSONL chat samples. Each sample is tokenised as:

```text
ids    = [prompt bytes] + [assistant completion bytes] + [EOS=256] + [pad=0 * n]
labels = [-100 * len(prompt)] + [assistant completion bytes] + [EOS=256] + [-100 * n]
```

The generated model expects labels aligned with ids and shifts them internally
(`labels[:, 1:]` predicts `logits[:, :-1]`). Prompt and padding labels are `-100`;
the assistant completion and its trailing EOS are real token ids.

### Mask counts per sample (`--sft-seq-len 64`, before the internal shift)

| # | user prompt | prompt_masked (-100) | pad_masked (-100) | assistant_targets (ids) | counted after shift |
|---|---|---|---|---|---|
| 0 | What color is the sky? | 40 | 6 | 18 | 18 |
| 1 | What color is grass? | 38 | 9 | 17 | 17 |
| 2 | What do cows say? | 35 | 14 | 15 | 15 |
| 3 | Name a fruit. | 31 | 25 | 8 | 8 |
| **total** | 4 samples | **144** | **54** | **58** | **58** |

**Before shift:** each row's prompt + assistant targets + padding = 64 labels
(4 x 64 = 256 positions; 144 prompt + 54 padding = 198 labels are `-100`, 58
assistant labels are token ids). **After the model's internal `labels[:, 1:]`
shift:** the first prompt token of each sample has no prediction target, so
4 prompt labels drop out: 140 prompt-masked + 54 pad-masked = 194 masked positions
and **58 assistant targets counted**; 194 + 58 = 4 x 63 = 252 positions.

The trainer prints these counts (see `logs/sft.log`):

```text
sft mask sample 00: prompt_masked=40 pad_masked=6 assistant_targets=18 assistant_targets_counted=18
sft mask sample 01: prompt_masked=38 pad_masked=9 assistant_targets=17 assistant_targets_counted=17
sft mask sample 02: prompt_masked=35 pad_masked=14 assistant_targets=15 assistant_targets_counted=15
sft mask sample 03: prompt_masked=31 pad_masked=25 assistant_targets=8 assistant_targets_counted=8
sft masking verified: samples=4 prompt_masked=144 pad_masked=54 assistant_targets=58 (prompt/pad labels are -100; every assistant target is counted)
```

### Loss instrumentation (assistant tokens counted, prompt/pad contribute zero)

On the first SFT step the trainer asserts that the batch's counted labels equal
the sum of assistant targets, then recomputes cross-entropy from only the valid
(assistant) positions and compares it with the model's reported `ce_loss`; it also
perturbs all masked (prompt/pad) logits to `1e6` and checks the loss is unchanged:

```text
sft loss check | assistant_only_ce=4.845236 reported_ce=4.845236 masked_logits_perturbed_ce=4.845236 (masked positions contribute zero)
```

The independent check in `scripts/minimal_training_pipeline.py` recomputed the
expected counts from `chat.jsonl` with the documented byte tokenizer and template;
all four matched (`masking_independent_expected[*].ok = true`). `masking.loss_check_ran`
is `true` and `masking.masking_verified` is `true` in the SFT run record.

### SFT losses

- 900 steps, batch 2, seq_len 64, seed 0, CPU; loss **4.8452 -> 0.2536**
  (deliberately overfits the four samples; this is a plumbing test).
- Checkpoint: `build/minimal_training_pipeline/checkpoints/sft.pt`
  (state dict + config + semantics + tokenizer + mode `sft` + 900-step loss list);
  the pipeline verified both checkpoints load with `load_state_dict(strict=True)` and
  that SFT changed weights relative to the pretrain checkpoint.
- Run record: `project/runs/m_619225451267/sft/run.json` (status `completed`).

Selected per-step SFT losses (full 900-step list in `result.json` `sft.losses`,
`logs/sft.log`, and the appendix below):

| step | loss |
|---|---|
| 1 | 4.8452 |
| 2 | 4.9192 |
| 5 | 4.8681 |
| 10 | 4.7940 |
| 20 | 4.6542 |
| 50 | 4.2188 |
| 60 | 4.1203 |
| 100 | 3.6877 |
| 200 | 2.9944 |
| 400 | 1.7438 |
| 600 | 0.8094 |
| 800 | 0.3361 |
| 900 | 0.2536 |

## 5. Step 3 - greedy generation in a new process

- Command: section 1; loads `checkpoints/sft.pt` + `tokenizer.json` in a fresh
  process.
- Prompt (`prompt.txt`): `User: What color is the sky?\nAssistant: ` (the same prompt
  as the first SFT sample; shown with escaped newline).
- Seed: **0**, `--max-new-tokens 40`, greedy argmax
  decoding. Two separate fresh processes produced identical results.
- Output (both runs): **`The sky is blue.\n`**
  as a Python-escaped string, i.e. `The sky is blue.` followed by a newline;
  18 generated tokens, `stopped_on_eos=true`.
- Full text: `User: What color is the sky?\nAssistant: The sky is blue.\n`.
- Generated token ids: 84, 104, 101, 32, 115, 107, 121, 32, 105, 115, 32, 98, 108, 117, 101, 46, 10, 256.
- Generation JSONs: `build/minimal_training_pipeline/generate_run1.json` and
  `generate_run2.json` (same `continuation`, `full_text`, `generated_token_ids`,
  `generated_tokens`, `stopped_on_eos`, `prompt`, `seed`).

Determinism test: the pytest test additionally launches the documented generation
command in another fresh subprocess and requires the continuation to equal the
pipeline's continuation exactly (non-empty).

## 6. What was added to the exported trainer / templates

`weasellm/templates/project_train.py.tmpl` (copied to `exports/train.py` on every
project export) extended the existing shared trainer without changing the
random-token pretrain interface:

- built-in `ByteTokenizer` (UTF-8 bytes, EOS=256, pad=0) and `--tokenizer bytes|<json>`;
  a JSON descriptor is validated against the byte contract; models with
  `vocab_size <= 256` get a clear refusal for data/generation modes;
- `--data <text>`: blank-line-paragraph pretraining with EOS per paragraph,
  deterministic seeded windows; `--seed` (default 0) seeds data order and init;
- `--sft-data <jsonl|json>`: `messages` (last message must be assistant) or
  `prompt`/`completion` samples; label masking with prompt/pad `-100` and assistant
  targets/EOS retained; per-sample counts printed; assertions that masked labels are
  `-100`, every assistant target is counted after shift, reported CE equals
  assistant-only CE, and perturbing masked logits leaves the loss unchanged;
- `--load-checkpoint` (state dict; checks semantics/tokenizer compatibility) and
  `--save-checkpoint` (in addition to the existing run-dir `checkpoint.pt`);
- `--generate --prompt/--prompt-file --max-new-tokens [--generate-out]`: greedy
  deterministic generation in a new process from a checkpoint;
- checkpoints keep `model_state_dict`/`config`/`semantics`/`steps`/`final_loss` and
  add `mode`, `seed`, `tokenizer`, `losses`; run records add mode/tokenizer/mask
  evidence and loss history, with existing keys preserved.

No compiler or model semantics were changed. Existing projects must re-export
(or otherwise refresh `exports/train.py` from the template) to pick up the new
trainer; the generated model files/configs are untouched by training.

Added files:

- `scripts/minimal_training_pipeline.py` - reproducible export -> pretrain -> SFT ->
  generate pipeline, writes `result.json` and logs;
- `tests/test_minimal_training_pipeline.py` - CPU end-to-end pytest test (tiny model,
  well under 120 s; ~13 s on the recorded run);
- `docs/MINIMAL_TRAINING_PIPELINE.md` and `docs/MINIMAL_TRAINING_PIPELINE_RESULT.json`.

## 7. Limits / honesty

- Only the plumbing path is validated. Loss quality, generation quality, tokenizer
  quality, GPU training, mixed precision, and large-model performance are out of scope.
- The toy model overfits four samples; generation works because the SFT prompt is
  one of those samples. It is deterministic, non-empty text from the fine-tuned
  checkpoint, not evidence of general instruction following.
- The byte tokenizer is built into `train.py`; `tokenizer.json` records and validates
  its contract rather than storing a learned vocabulary. Any export with
  `vocab_size > 256` is compatible.
- Existing pretrain/run behavior was kept: the no-data random-token path, config
  compatibility checks, run directory layout, and checkpoint's original keys still work.

## 8. Tests and gates

- `pytest -q` (full suite, primary python, CPU): 850 passed, 2 skipped in 158.08s (baseline 849 passed, 2 skipped + the new pipeline test; no weakening)
- `gui_dogfood.py`: exit code 0 (8/8 workflows PASS, failed=[], run as `python scripts/gui_dogfood.py --out build/gui_dogfood_gate`)
- New focused test: `pytest -q tests/test_minimal_training_pipeline.py` -> 1 passed in 12.97s

## Appendix: all 900 SFT per-step losses

Compact `step: loss` list generated from `docs/MINIMAL_TRAINING_PIPELINE_RESULT.json`
(`sft.losses`); the same values are in `build/minimal_training_pipeline/logs/sft.log`.

```text
1: 4.8452, 2: 4.9192, 3: 4.8399, 4: 4.8409, 5: 4.8681, 6: 4.7676, 7: 4.8177, 8: 4.7472, 9: 4.7247, 10: 4.7940
11: 4.6955, 12: 4.7657, 13: 4.6751, 14: 4.7176, 15: 4.7033, 16: 4.6325, 17: 4.6741, 18: 4.6049, 19: 4.5810, 20: 4.6542
21: 4.5525, 22: 4.6269, 23: 4.5512, 24: 4.5576, 25: 4.5851, 26: 4.4845, 27: 4.5356, 28: 4.4675, 29: 4.4700, 30: 4.4762
31: 4.4274, 32: 4.4685, 33: 4.4170, 34: 4.4228, 35: 4.4094, 36: 4.3784, 37: 4.4022, 38: 4.3367, 39: 4.4023, 40: 4.2985
41: 4.3764, 42: 4.2735, 43: 4.2897, 44: 4.2934, 45: 4.2645, 46: 4.2686, 47: 4.2760, 48: 4.2112, 49: 4.2158, 50: 4.2188
51: 4.1618, 52: 4.2418, 53: 4.1814, 54: 4.1570, 55: 4.1793, 56: 4.1150, 57: 4.1324, 58: 4.1107, 59: 4.0795, 60: 4.1203
61: 4.1354, 62: 4.0312, 63: 4.0522, 64: 4.0495, 65: 4.0285, 66: 4.0261, 67: 4.0371, 68: 3.9750, 69: 3.9487, 70: 4.0302
71: 3.9401, 72: 3.9777, 73: 3.9658, 74: 3.9060, 75: 3.9416, 76: 3.8849, 77: 3.8571, 78: 3.9397, 79: 3.8707, 80: 3.8645
81: 3.9064, 82: 3.8046, 83: 3.8099, 84: 3.8437, 85: 3.7882, 86: 3.8225, 87: 3.8409, 88: 3.7423, 89: 3.7476, 90: 3.7811
91: 3.7493, 92: 3.7365, 93: 3.7270, 94: 3.7202, 95: 3.7104, 96: 3.6996, 97: 3.6717, 98: 3.7056, 99: 3.6531, 100: 3.6877
101: 3.6547, 102: 3.6467, 103: 3.6595, 104: 3.6111, 105: 3.6411, 106: 3.5947, 107: 3.5861, 108: 3.6161, 109: 3.6073, 110: 3.5619
111: 3.5691, 112: 3.5630, 113: 3.6091, 114: 3.5106, 115: 3.5920, 116: 3.4956, 117: 3.4872, 118: 3.5699, 119: 3.5079, 120: 3.4993
121: 3.4914, 122: 3.4861, 123: 3.4610, 124: 3.4904, 125: 3.4825, 126: 3.4400, 127: 3.5016, 128: 3.4066, 129: 3.4183, 130: 3.4466
131: 3.4391, 132: 3.3975, 133: 3.4579, 134: 3.3653, 135: 3.3768, 136: 3.4043, 137: 3.4286, 138: 3.3393, 139: 3.3832, 140: 3.3445
141: 3.3685, 142: 3.3324, 143: 3.3256, 144: 3.3492, 145: 3.2932, 146: 3.3694, 147: 3.2800, 148: 3.3564, 149: 3.2678, 150: 3.3427
151: 3.3037, 152: 3.2690, 153: 3.2626, 154: 3.2852, 155: 3.3087, 156: 3.2273, 157: 3.2213, 158: 3.2893, 159: 3.2822, 160: 3.2049
161: 3.2255, 162: 3.2225, 163: 3.1877, 164: 3.2498, 165: 3.2025, 166: 3.1971, 167: 3.1649, 168: 3.2238, 169: 3.1530, 170: 3.2112
171: 3.2036, 172: 3.1388, 173: 3.1752, 174: 3.1340, 175: 3.1280, 176: 3.1576, 177: 3.1320, 178: 3.1256, 179: 3.1519, 180: 3.0939
181: 3.0879, 182: 3.1344, 183: 3.0970, 184: 3.0904, 185: 3.0838, 186: 3.0812, 187: 3.0753, 188: 3.0671, 189: 3.0906, 190: 3.0385
191: 3.0480, 192: 3.0485, 193: 3.0198, 194: 3.0662, 195: 3.0208, 196: 3.0285, 197: 2.9989, 198: 3.0402, 199: 3.0098, 200: 2.9944
201: 2.9864, 202: 2.9936, 203: 2.9651, 204: 3.0049, 205: 2.9601, 206: 2.9727, 207: 2.9472, 208: 2.9631, 209: 2.9563, 210: 2.9281
211: 2.9590, 212: 2.9116, 213: 2.9093, 214: 2.9289, 215: 2.8959, 216: 2.9187, 217: 2.9135, 218: 2.8764, 219: 2.8697, 220: 2.8970
221: 2.9011, 222: 2.8550, 223: 2.8865, 224: 2.8416, 225: 2.8371, 226: 2.8709, 227: 2.8639, 228: 2.8213, 229: 2.8119, 230: 2.8450
231: 2.8369, 232: 2.7992, 233: 2.7837, 234: 2.8169, 235: 2.8111, 236: 2.7760, 237: 2.8015, 238: 2.7604, 239: 2.7584, 240: 2.7829
241: 2.7733, 242: 2.7327, 243: 2.7239, 244: 2.7569, 245: 2.7514, 246: 2.7043, 247: 2.7391, 248: 2.7079, 249: 2.6861, 250: 2.7256
251: 2.6842, 252: 2.7097, 253: 2.6735, 254: 2.6971, 255: 2.6924, 256: 2.6417, 257: 2.6342, 258: 2.6746, 259: 2.6631, 260: 2.6324
261: 2.6570, 262: 2.6179, 263: 2.6108, 264: 2.6370, 265: 2.5857, 266: 2.6252, 267: 2.5700, 268: 2.6146, 269: 2.6045, 270: 2.5689
271: 2.5903, 272: 2.5566, 273: 2.5487, 274: 2.5702, 275: 2.5359, 276: 2.5568, 277: 2.5557, 278: 2.5008, 279: 2.5433, 280: 2.4876
281: 2.4983, 282: 2.5169, 283: 2.4857, 284: 2.5041, 285: 2.5010, 286: 2.4663, 287: 2.4930, 288: 2.4390, 289: 2.4287, 290: 2.4789
291: 2.4352, 292: 2.4583, 293: 2.4447, 294: 2.4190, 295: 2.4086, 296: 2.4328, 297: 2.4231, 298: 2.3907, 299: 2.4176, 300: 2.3565
301: 2.4034, 302: 2.3449, 303: 2.3803, 304: 2.3529, 305: 2.3455, 306: 2.3597, 307: 2.3537, 308: 2.3282, 309: 2.3204, 310: 2.3355
311: 2.3269, 312: 2.3034, 313: 2.3112, 314: 2.2902, 315: 2.2842, 316: 2.2928, 317: 2.3011, 318: 2.2392, 319: 2.2354, 320: 2.2832
321: 2.2603, 322: 2.2486, 323: 2.2409, 324: 2.2508, 325: 2.2532, 326: 2.1935, 327: 2.2287, 328: 2.2014, 329: 2.2009, 330: 2.2130
331: 2.2125, 332: 2.1591, 333: 2.1704, 334: 2.1758, 335: 2.1776, 336: 2.1567, 337: 2.1461, 338: 2.1529, 339: 2.1382, 340: 2.1352
341: 2.1211, 342: 2.1262, 343: 2.1141, 344: 2.1048, 345: 2.0953, 346: 2.0983, 347: 2.0826, 348: 2.0810, 349: 2.0680, 350: 2.0716
351: 2.0825, 352: 2.0219, 353: 2.0410, 354: 2.0457, 355: 1.9997, 356: 2.0513, 357: 2.0236, 358: 2.0110, 359: 2.0041, 360: 2.0024
361: 2.0189, 362: 1.9539, 363: 1.9786, 364: 1.9754, 365: 1.9928, 366: 1.9271, 367: 1.9800, 368: 1.9144, 369: 1.9664, 370: 1.9006
371: 1.9296, 372: 1.9209, 373: 1.9134, 374: 1.9121, 375: 1.9037, 376: 1.8969, 377: 1.8528, 378: 1.9121, 379: 1.8762, 380: 1.8719
381: 1.8268, 382: 1.8860, 383: 1.8804, 384: 1.8072, 385: 1.8000, 386: 1.8622, 387: 1.8236, 388: 1.8229, 389: 1.8151, 390: 1.8057
391: 1.8293, 392: 1.7546, 393: 1.7869, 394: 1.7815, 395: 1.7348, 396: 1.7986, 397: 1.7926, 398: 1.7150, 399: 1.7493, 400: 1.7438
401: 1.7352, 402: 1.7333, 403: 1.7246, 404: 1.7193, 405: 1.7433, 406: 1.6660, 407: 1.6993, 408: 1.6976, 409: 1.6870, 410: 1.6853
411: 1.7055, 412: 1.6321, 413: 1.6626, 414: 1.6596, 415: 1.6496, 416: 1.6461, 417: 1.6369, 418: 1.6365, 419: 1.6250, 420: 1.6216
421: 1.6182, 422: 1.6075, 423: 1.5659, 424: 1.6281, 425: 1.5864, 426: 1.5899, 427: 1.5763, 428: 1.5763, 429: 1.5681, 430: 1.5571
431: 1.5569, 432: 1.5473, 433: 1.5437, 434: 1.5396, 435: 1.5365, 436: 1.5236, 437: 1.5222, 438: 1.5235, 439: 1.5344, 440: 1.4733
441: 1.5070, 442: 1.4832, 443: 1.4815, 444: 1.4893, 445: 1.4760, 446: 1.4791, 447: 1.4944, 448: 1.4259, 449: 1.4180, 450: 1.4818
451: 1.4435, 452: 1.4394, 453: 1.4319, 454: 1.4302, 455: 1.4204, 456: 1.4263, 457: 1.4376, 458: 1.3739, 459: 1.4063, 460: 1.3928
461: 1.3771, 462: 1.3999, 463: 1.3879, 464: 1.3662, 465: 1.3682, 466: 1.3669, 467: 1.3453, 468: 1.3652, 469: 1.3144, 470: 1.3716
471: 1.3347, 472: 1.3380, 473: 1.3394, 474: 1.3065, 475: 1.3276, 476: 1.2936, 477: 1.3065, 478: 1.2997, 479: 1.2610, 480: 1.3200
481: 1.2831, 482: 1.2832, 483: 1.2409, 484: 1.2960, 485: 1.2920, 486: 1.2245, 487: 1.2819, 488: 1.2147, 489: 1.2225, 490: 1.2542
491: 1.2330, 492: 1.2308, 493: 1.2014, 494: 1.2348, 495: 1.2162, 496: 1.2100, 497: 1.2206, 498: 1.1760, 499: 1.1962, 500: 1.1906
501: 1.1862, 502: 1.1816, 503: 1.1927, 504: 1.1473, 505: 1.1420, 506: 1.1805, 507: 1.1313, 508: 1.1718, 509: 1.1476, 510: 1.1469
511: 1.1102, 512: 1.1553, 513: 1.0989, 514: 1.1504, 515: 1.1459, 516: 1.0856, 517: 1.0808, 518: 1.1338, 519: 1.1063, 520: 1.0984
521: 1.0653, 522: 1.1112, 523: 1.1069, 524: 1.0521, 525: 1.0987, 526: 1.0437, 527: 1.0906, 528: 1.0362, 529: 1.0291, 530: 1.0859
531: 1.0741, 532: 1.0187, 533: 1.0489, 534: 1.0398, 535: 1.0414, 536: 1.0307, 537: 0.9952, 538: 1.0485, 539: 1.0486, 540: 0.9854
541: 1.0206, 542: 1.0058, 543: 0.9692, 544: 1.0240, 545: 1.0209, 546: 0.9567, 547: 0.9844, 548: 0.9913, 549: 1.0033, 550: 0.9471
551: 0.9678, 552: 0.9755, 553: 0.9898, 554: 0.9236, 555: 0.9529, 556: 0.9593, 557: 0.9760, 558: 0.9114, 559: 0.9043, 560: 0.9714
561: 0.9585, 562: 0.9048, 563: 0.9254, 564: 0.9335, 565: 0.9483, 566: 0.8937, 567: 0.8845, 568: 0.9569, 569: 0.9354, 570: 0.8787
571: 0.9313, 572: 0.8645, 573: 0.9137, 574: 0.8949, 575: 0.8795, 576: 0.9019, 577: 0.9155, 578: 0.8372, 579: 0.8360, 580: 0.9023
581: 0.8946, 582: 0.8310, 583: 0.8299, 584: 0.8925, 585: 0.8190, 586: 0.8762, 587: 0.8163, 588: 0.8684, 589: 0.8309, 590: 0.8436
591: 0.8256, 592: 0.8381, 593: 0.8154, 594: 0.8303, 595: 0.7794, 596: 0.8396, 597: 0.8356, 598: 0.7670, 599: 0.7956, 600: 0.8094
601: 0.7644, 602: 0.8202, 603: 0.7506, 604: 0.8131, 605: 0.7524, 606: 0.8093, 607: 0.7453, 608: 0.7993, 609: 0.7633, 610: 0.7789
611: 0.7254, 612: 0.7885, 613: 0.7698, 614: 0.7474, 615: 0.7760, 616: 0.7182, 617: 0.7733, 618: 0.7049, 619: 0.7504, 620: 0.7296
621: 0.7582, 622: 0.7006, 623: 0.7395, 624: 0.7185, 625: 0.7143, 626: 0.7304, 627: 0.7278, 628: 0.7064, 629: 0.6803, 630: 0.7351
631: 0.6668, 632: 0.7290, 633: 0.7254, 634: 0.6588, 635: 0.7211, 636: 0.6534, 637: 0.6992, 638: 0.6775, 639: 0.7066, 640: 0.6503
641: 0.6696, 642: 0.6864, 643: 0.6822, 644: 0.6613, 645: 0.6583, 646: 0.6745, 647: 0.6863, 648: 0.6224, 649: 0.6807, 650: 0.6158
651: 0.6133, 652: 0.6728, 653: 0.6077, 654: 0.6679, 655: 0.6309, 656: 0.6484, 657: 0.6600, 658: 0.5935, 659: 0.6504, 660: 0.5994
661: 0.5859, 662: 0.6473, 663: 0.6302, 664: 0.6081, 665: 0.6345, 666: 0.5851, 667: 0.6297, 668: 0.5803, 669: 0.5779, 670: 0.6227
671: 0.6197, 672: 0.5704, 673: 0.5570, 674: 0.6172, 675: 0.6017, 676: 0.5785, 677: 0.5756, 678: 0.5951, 679: 0.5707, 680: 0.5899
681: 0.5660, 682: 0.5851, 683: 0.5613, 684: 0.5805, 685: 0.5298, 686: 0.5880, 687: 0.5354, 688: 0.5792, 689: 0.5309, 690: 0.5749
691: 0.5434, 692: 0.5618, 693: 0.5593, 694: 0.5370, 695: 0.5349, 696: 0.5524, 697: 0.5618, 698: 0.5034, 699: 0.5262, 700: 0.5438
701: 0.5526, 702: 0.4951, 703: 0.5180, 704: 0.5350, 705: 0.5327, 706: 0.5128, 707: 0.5278, 708: 0.5081, 709: 0.5321, 710: 0.4879
711: 0.5029, 712: 0.5175, 713: 0.4983, 714: 0.5147, 715: 0.5107, 716: 0.4928, 717: 0.5161, 718: 0.4729, 719: 0.4897, 720: 0.5012
721: 0.4837, 722: 0.5038, 723: 0.4940, 724: 0.4795, 725: 0.4774, 726: 0.4898, 727: 0.4898, 728: 0.4774, 729: 0.4932, 730: 0.4446
731: 0.4449, 732: 0.4923, 733: 0.4753, 734: 0.4668, 735: 0.4851, 736: 0.4409, 737: 0.4906, 738: 0.4334, 739: 0.4282, 740: 0.4780
741: 0.4741, 742: 0.4251, 743: 0.4221, 744: 0.4749, 745: 0.4636, 746: 0.4241, 747: 0.4437, 748: 0.4622, 749: 0.4337, 750: 0.4489
751: 0.4594, 752: 0.4171, 753: 0.4440, 754: 0.4262, 755: 0.4501, 756: 0.4083, 757: 0.4332, 758: 0.4200, 759: 0.4425, 760: 0.3942
761: 0.3998, 762: 0.4353, 763: 0.4094, 764: 0.4225, 765: 0.4063, 766: 0.4185, 767: 0.3891, 768: 0.4228, 769: 0.3791, 770: 0.4210
771: 0.3966, 772: 0.4074, 773: 0.4053, 774: 0.3920, 775: 0.3714, 776: 0.4114, 777: 0.3736, 778: 0.4048, 779: 0.3650, 780: 0.4058
781: 0.3992, 782: 0.3665, 783: 0.3930, 784: 0.3758, 785: 0.3879, 786: 0.3732, 787: 0.3533, 788: 0.3910, 789: 0.3871, 790: 0.3550
791: 0.3781, 792: 0.3647, 793: 0.3824, 794: 0.3439, 795: 0.3597, 796: 0.3706, 797: 0.3682, 798: 0.3557, 799: 0.3742, 800: 0.3361
801: 0.3689, 802: 0.3388, 803: 0.3376, 804: 0.3675, 805: 0.3653, 806: 0.3294, 807: 0.3558, 808: 0.3433, 809: 0.3519, 810: 0.3398
811: 0.3571, 812: 0.3219, 813: 0.3248, 814: 0.3505, 815: 0.3499, 816: 0.3207, 817: 0.3194, 818: 0.3470, 819: 0.3445, 820: 0.3180
821: 0.3358, 822: 0.3258, 823: 0.3073, 824: 0.3396, 825: 0.3206, 826: 0.3294, 827: 0.3178, 828: 0.3268, 829: 0.3259, 830: 0.3138
831: 0.3287, 832: 0.3012, 833: 0.3268, 834: 0.2952, 835: 0.3076, 836: 0.3168, 837: 0.3054, 838: 0.3143, 839: 0.3183, 840: 0.2918
841: 0.3107, 842: 0.2996, 843: 0.2985, 844: 0.3070, 845: 0.2831, 846: 0.3107, 847: 0.2809, 848: 0.3083, 849: 0.3061, 850: 0.2812
851: 0.2767, 852: 0.3036, 853: 0.2781, 854: 0.3005, 855: 0.2942, 856: 0.2841, 857: 0.2918, 858: 0.2821, 859: 0.2716, 860: 0.2937
861: 0.2666, 862: 0.2921, 863: 0.2675, 864: 0.2894, 865: 0.2883, 866: 0.2645, 867: 0.2810, 868: 0.2717, 869: 0.2615, 870: 0.2831
871: 0.2820, 872: 0.2585, 873: 0.2748, 874: 0.2656, 875: 0.2727, 876: 0.2637, 877: 0.2758, 878: 0.2527, 879: 0.2518, 880: 0.2729
881: 0.2484, 882: 0.2705, 883: 0.2569, 884: 0.2639, 885: 0.2629, 886: 0.2541, 887: 0.2654, 888: 0.2424, 889: 0.2514, 890: 0.2580
891: 0.2407, 892: 0.2612, 893: 0.2551, 894: 0.2469, 895: 0.2531, 896: 0.2452, 897: 0.2563, 898: 0.2348, 899: 0.2339, 900: 0.2536
```
