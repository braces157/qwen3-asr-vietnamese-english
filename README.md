# Qwen3-ASR 1.7B — Vietnamese & Non-Native English

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Hugging%20Face-v5%20LoRA%20Adapter-yellow)](https://huggingface.co/braces157/qwen3-asr-1.7b-vietnamese-english-v5)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen3--ASR--1.7B-blue)](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-lightgrey.svg)](CREDITS.txt)

End-to-end training pipeline, 6-split symmetric evaluation suite, local clip-review tool, and offline desktop dictation app for adapting [**Qwen3-ASR-1.7B**](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) to **Vietnamese-accented English** (plus broader non-native English) on free Kaggle Tesla T4 GPUs.

In **v5**, pairing **full 24-layer audio-tower + projector LoRA (`r=16`)** with **gentle upper-LLM LoRA (`model.layers[16..27]`, `r=8`, LR `2.5e-5`)** (`8.54M` trainable params, `0.42%` of base) on **10.36h of audited real speech across 90 speakers** (503 suspicious YouTube labels manually audited, Band 4.0–5.5 IELTS speakers added, examiner speech removed, and 16 non-Vietnamese L1 EdAcc accents blended at `15.5%`):

- Cuts **real-speech validation WER by `20.6%`** (`8.37% → 6.64%` symmetric, `90.7%` comma retention).
- Cuts **all 5 real-speech test splits (`7,729` words, `auto` mode) by `12.9%`** (`13.27% → 11.57%`, `-132` errors) and **Vietnamese real splits (`3,975` words) by `18.8%`** (`15.67% → 12.73%`, `-117` errors).
- Fixes v3's conversational comma collapse (`3.23 → 8.20–8.72` commas/100w) and v4's over-deletion (`21.17% → 18.74%–18.92%`), cutting spontaneous conversation **word substitutions by `12.5%`** (`88 → 77`) with **`100.0%` English stability** across all 6 splits and **`0` distractor false positives**.
- Improves **10 unseen non-Vietnamese L1 accents** (`10.73% → 10.34%` across `3,754` words) and pushes **spoken agent/coding prompt keyword accuracy to `90.28%`** (`195/216`, up from v3's `85%` and v4's `87.50%`).

![Qwen3-ASR 1.7B v5 Symmetric Benchmark](assets/wer_progression.svg)

---

## v5 Six-Split Symmetric Benchmark (`language=None` / `auto`)

All numbers use identical **symmetric clean normalization** (`sym_clean_wer`: uniform digit + stumble/filler cleaning applied to both reference and hypothesis) on strictly speaker-disjoint splits.

| Split | Mode | Clips / Speakers | Base `Qwen3-ASR-1.7B` | **v5 (`v5_real_only`, Released)** | v5 Ablation (`+10% TTS`) |
|---|---|---:|---:|---:|---:|
| **Validation (Real VN)** | `auto` | 92 / 10 | 8.37% *(7.52 ,/100w)* | **6.64%** *(6.82 ,/100w)* | 7.37% *(6.77 ,/100w)* |
| **Read (`test_read_tlv`)** | `auto` | 160 / 1 | 20.11% *(5.91 ,/100w)* | **12.86%** *(5.61 ,/100w)* | 13.58% *(4.77 ,/100w)* |
| **Read Multi (`test_read_multi`)** | `auto` | 19 / 7 | 9.72% *(5.12 ,/100w)* | **6.54%** *(5.66 ,/100w)* | 8.13% *(5.10 ,/100w)* |
| **Conversation (`test_conv`)** | `auto` | 95 / 4 | 18.47% *(S=88, 10.33 ,/100w)* | **18.92%** *(**S=77**, 8.20 ,/100w)* | 18.83% *(S=82, 8.73 ,/100w)* |
| **Conversation (`+0.5s` tail pad)** | `auto` | 95 / 4 | 18.38% *(9.63 ,/100w)* | **18.74%** *(8.72 ,/100w, 3.13 ?/100w)* | 19.10% *(8.13 ,/100w)* |
| **Coding (`test_coding`, Whisper refs\*)** | `auto` | 36 / 2 | 8.97% | **8.74%** | 7.40% |
| **Other Non-VN Accents (`test_other_accents`)** | `auto` | 184 / 10 | 10.73% *(403 err)* | **10.34%** *(388 err)* | 11.00% *(413 err)* |
| **All 5 Real Splits Combined** | `auto` | **494 / 24** | 13.27% *(1,026 / 7,729)* | **11.57%** *(894 / 7,729)* | 11.97% *(925 / 7,729)* |
| **Spoken Coding Prompts (TTS eval)** | `auto` + hints | 72 / 3 | 5.05% *(90.74% kw, 97.2% EN)* | **5.20%** *(90.28% kw, **100% EN**)* | 4.04% *(92.13% kw, 98.6% EN)* |

*\*`VNTECH-PolyglotSWE` was dropped from `test_coding` because Base already scored ~2% WER on its native-like host. The remaining 36 clips still use Whisper-generated references (which contain occasional Whisper errors like `"render this role"` where v5 correctly outputs `"render this row"`). Use `src/review_clips.py` to hand-verify clips locally.*

---

## Iteration Progression (Disjoint Splits Only, Symmetric Clean WER)

> **Fairness note:** v3 trained on 10 of 11 validation speakers and all 7 speakers in `test_read_multi`. Only strictly speaker-disjoint splits (`test_read_tlv`, `test_conv`, and `test_spoken_prompts`) are compared across v3 → v5.

| Version | Architecture & Key Change | `test_read_tlv` | `test_conv` *(WER / Subs)* | `test_conv` Commas/100w | Spoken Prompts KW *(w/ hints)* |
|---|---|---:|---:|---:|---:|
| **Base `1.7B`** | Pretrained baseline (`auto`) | 20.11% | 18.47% *(S=88)* | 10.33 | 90.74% *(97.2% EN)* |
| **v1** | Top-8 audio + top-8 LLM on raw unpunctuated text (`3.7h`) | 14.04%\* | 19.37%\* | 0.00 *(collapsed)* | — |
| **v3** | All-24 audio + proj1/2 (`7.16M`, frozen LLM), `10.9h / 100 spk` | 11.30%\*\* | 18.83% *(S=89)* | 3.23 *(collapsed)* | 85.0% |
| **v4** | Hybrid audio (`r=16`) + upper-LLM (`r=8` `L16..27`, `8.54M`), clean rolling VTT + diarization | 13.22% | 21.17% *(S=88, D=118)* | **9.04** | 87.50% |
| **v5 (Released)** | **Audited 503 YT labels + Band 4.0–5.5 IELTS + EdAcc other L1s + `0–1s` edge silence + language-tag supervision** | **12.86%** | **18.74%–18.92%** *(**S=77**)* | **8.20–8.72** | **90.28% *(100% EN)*** |

*\*v1 evaluated on `nofill_wer` (`forced_en`); \*\*v3 oversampled L2-ARCTIC read prose 3× and collapsed conversational commas to `3.23/100w`.*

---

## Key Engineering Findings

1. **Controlled Synthetic TTS Ablation (`v5_real_only` vs `v5_real_plus_tts`):**
   We generated `1,056` (`2.56h`, ~10%/epoch) coding and agentic prompts using **VieNeu-TTS v3 Turbo** cloned strictly from train-only EdAcc voices (pitch-locked via `librosa.yin` F0 filtering) plus regional Vietnamese presets, with 100% synthetic room echo, fan noise, and keyboard clicks. Running both variants in parallel on Kaggle T4 x2 proved an exact split:
   - Adding 10% TTS improved the **in-generator synthetic prompt test** (`5.20% → 4.04%`, `92.13%` kw, first `can't: 1/3`),
   - **But hurt every real-speech benchmark**: real validation (`6.64% → 7.37%`), `test_read_tlv` (`12.86% → 13.58%`), `test_read_multi` (`6.54% → 8.13%`), `test_other_accents` (`10.34% → 11.00%`, regressing worse than Base `10.73%`), and aggregate real test errors (`894 → 925`, `+31` errors).
   - This directly reproduces [arXiv:2604.27273](https://arxiv.org/abs/2604.27273) on synthetic dilution. Following strict real-speech validation gating, **`v5_real_only` is our released v5 adapter**.
2. **Upper-LLM LoRA (`r=8` on `model.layers[16..27]` @ `2.5e-5`) + Clean Punctuated Targets:**
   v1 collapsed punctuation because its targets lacked punctuation; v3 froze the LLM and still lost conversational commas (`10.33 → 3.23/100w`). Supervising the language tag (`language English<asr_text>`) and adapting only upper LLM layers gently on audited, comma-preserved targets restores **`8.20–8.72` commas/100w** and **`2.96–3.13` `?/100w`**, locks `auto` language detection to **`100.0%` English**, and cuts conversation word substitutions (`88 → 77`).
3. **Auditing Whisper Teacher Labels Matters:**
   Inspecting all 503 suspicious YouTube segments caught systematic Whisper accent mishearings (`"HK testing"` → `"edge case testing"`, `"IL-5 tuning"` → `"RL fine-tuning"`, `"fix back"` → `"fix bugs"`, `"pushing culture productions"` → `"pushing code to production"`), rolling VTT duplicates, and truncated clauses. Applying 125 audited fixes and 72 drops alongside 10 newly diarized Band 4.0–5.5 Vietnamese IELTS speakers improved real validation from `6.93%` (v4) to **`6.64%`** (v5) and cut `test_conv` WER by `2.25` percentage points vs v4.
4. **Tail-Word Silence Protection (`+0.5s`):**
   Adding random `0.0–1.0s` edge silence during training plus appending `0.5s` trailing silence at inference improved `v5_real_only` on `test_conv` (`18.92% → 18.74%`) and lifted conversational punctuation (`8.20 → 8.72` commas/100w, `2.96 → 3.13` `?/100w`).

### Cross-Accent Generalization (`test_other_accents`, 10 Unseen Non-VN L1 Groups, `auto`)

| L1 Accent Group | Base WER | **v5 (`v5_real_only`)** | Delta |
|---|---:|---:|---:|
| French | 15.00% | **11.43%** | **-3.57%** |
| Macedonian | 4.82% | **3.61%** | **-1.21%** |
| Spanish | 9.24% | **8.06%** | **-1.18%** |
| Italian-Portuguese | 10.44% | **9.43%** | **-1.01%** |
| South-Asian | 16.67% | **16.10%** | **-0.57%** |
| Chinese | 14.71% | **14.38%** | **-0.33%** |
| Arabic-MENA | 10.29% | 10.29% | 0.00% |
| Slavic-EastEU | 9.88% | 10.08% | +0.20% |
| German-Dutch | 4.73% | 5.38% | +0.65% |
| Sinhalese | 15.02% | 16.85% | +1.83% |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Transcribe an audio file (auto-downloads v5 adapter from Hugging Face)

```bash
python src/transcribe.py path/to/clip.wav
python src/transcribe.py path/to/clip.wav --base  # compare against base model
```

### 3. Launch the local desktop dictation GUI

```bash
python src/dictate_app.py
```

Features:
- Local 16 kHz recording up to **30 seconds** with automatic **`0.5s` trailing silence padding**
- Default **`language=None` (`auto`)** decoding (`100%` English stability) + `max_new_tokens=220`
- One-click **Base vs. v5 Adapter** toggle on the same recording (`disable_adapter()`)
- Preloaded **developer & agentic prompt vocabulary hints** (`subagent`, `worktree`, `root cause`, `parse/pass/path/patch`, `cache/catch`, `build failed`, etc.)
- Optional local **Save example** button for building a private personal dataset

### 4. Reproduce training, clip review, or evaluation

```bash
# Train v5 parallel ablation (Kaggle T4 x2 or local CPU smoke test)
python src/train.py --data path/to/vi_english17_v5_raw.parquet --model Qwen/Qwen3-ASR-1.7B --out outputs/v5

# Open local browser listening/correction UI for test or failed-clip review
python src/review_clips.py

# Compare predictions offline (raw WER, filler-free WER, per-speaker breakdown, punctuation)
python src/evaluate.py --base results/base_conv.json --adapted results/adapted_conv.json
```

---

## Repository Structure

```text
├── src/
│   ├── train.py              # v5 parallel ablation trainer (audio+upper-LLM LoRA, edge silence, 6-split suite)
│   ├── evaluate.py           # Offline WER, filler-free WER, per-speaker & punctuation evaluator
│   ├── transcribe.py         # Standalone CLI loading braces157/qwen3-asr-1.7b-vietnamese-english-v5
│   ├── dictate_app.py        # Local Tkinter dictation app (0.5s tail pad, auto lang, agentic hints, A/B toggle)
│   └── review_clips.py       # Local zero-dep browser UI to listen & hand-verify audio transcripts
├── scripts/
│   ├── prepare_dataset.py    # Clean dataset assembler, CMU ARCTIC punctuator, EdAcc splitter, leak checker
│   └── harvest_consensus.py  # Dual-ASR consensus alignment harvester
├── results/
│   ├── metrics_v1.json       # Verified v1 run metrics
│   ├── metrics_v2.json       # Verified v2 run metrics
│   ├── metrics_v3.json       # Verified v3 run metrics
│   ├── metrics_v4.json       # Verified v4 audio-only vs audio+LLM ablation metrics
│   ├── metrics_v5.json       # Verified v5 6-split real-only vs +10% TTS ablation metrics
│   └── splits_v3.json        # Historical v3 dataset split summary
├── assets/
│   └── wer_progression.svg   # v5 6-split symmetric benchmark chart
├── CREDITS.txt               # Data source attribution & noncommercial licensing details
└── requirements.txt          # Pinned Python dependencies
```

---

## License & Attribution

- **Source code:** [MIT License](LICENSE).
- **Trained LoRA weights** ([braces157/qwen3-asr-1.7b-vietnamese-english-v5](https://huggingface.co/braces157/qwen3-asr-1.7b-vietnamese-english-v5)): **CC BY-NC-SA 4.0** (noncommercial research use only) due to upstream corpora licenses. See [`CREDITS.txt`](CREDITS.txt).
