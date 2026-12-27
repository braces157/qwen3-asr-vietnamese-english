# Qwen3-ASR 1.7B — Vietnamese & Non-Native English

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Hugging%20Face-v6%20LoRA%20Adapter-yellow)](https://huggingface.co/braces157/qwen3-asr-1.7b-vietnamese-english-v6)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen3--ASR--1.7B-blue)](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-lightgrey.svg)](CREDITS.txt)

End-to-end training pipeline, 6-split symmetric evaluation suite, exact LoRA weight-soup builder, local clip-review tool, and offline desktop dictation app for adapting [**Qwen3-ASR-1.7B**](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) to **Vietnamese-accented English** (plus broader non-native English) on free Kaggle Tesla T4 GPUs — deployed in [**Echo**](https://github.com/braces157/echo) on Vulkan GGUF.

In **v6**, we trained **100% real human speech** (`7,257` clips / `140` speakers / `14.66h` / `789` long `15s+` clips, zero synthetic TTS) with a **~16%/epoch clean modern English anchor**, **2.5× more real Vietnamese SWE/coding speakers** (`478` clips across 10 speakers, with `BaseQwen` `language=None` filtering removing 45 non-English segments), faithful filler-only targets (no forced digit rewriting or stumble deletion), and combined both parallel T4 x2 architectures (`v6_balanced_r16` + `v6_deep_r24_mlp` with EMA + WiSE-FT) into an exact linear LoRA weight soup (`v6_soup_pure`, `max_abs_err = 7.52e-7`, `41.8 MB`, zero extra runtime cost once merged to GGUF):

- Cuts **zero-leakage multi-domain validation errors by `5.6%` vs v5** (`324 → 306` / `5,208` words across `15` unseen speakers in Echo Vulkan GGUF `Q8_0+Q5_K_M`, `val_obj 0.06177 → 0.05813`).
- Cuts **spontaneous Vietnamese conversation WER** (`test_conv`, 4 unseen EdAcc VN speakers, Echo GGUF) by **`-1.50%` sym / `-7.27%` raw** (`21.01% → 19.51%`, raw `32.29% → 25.02%`) and **`-1.50%` sym / `-6.45%` raw with Echo hints** (`20.39% → 18.89%`, raw `31.25% → 24.80%`, **`0` distractor false positives**, **`100.0%` English stability**).
- Sets a new record on **real Vietnamese SWE/coding talks** (`test_coding`: `8.14% → 7.71%` in Echo GGUF) and cuts **unhinted coding prompt WER by `-4.04%`** (`13.56% → 9.52%`, `+6.90%` keyword accuracy; raw WER with hints `6.06% → 5.19%`).
- Runs in **`1.54 GB` VRAM (`Q5_K_M` text + `Q8_0` audio)** at **`343 ms` mean warm latency** on Intel Arc 130T Vulkan — verified within `0.05%` of lossless `F16+audF16` (`3.90 GB`) while running **`38%` faster**.

![Qwen3-ASR 1.7B v6 Real-World Echo GGUF Benchmark](assets/wer_progression.svg)

---

## v6 Benchmarks (`language=None` / `auto`)

### 1. Echo Production Vulkan GGUF (`audio.gguf Q8_0` + `text.gguf Q5_K_M`, `+0.5s` tail)

All numbers use identical **symmetric clean normalization** (`sym_clean_wer`) plus exact raw WER on strictly speaker-disjoint splits.

| Split / Mode | v5 (`v5_real_only`) | **v6 (`v6_soup_pure`, Released)** | Delta (v6 vs v5) |
|---|---:|---:|---:|
| **Zero-leak Val (`183` clips / 15 spks)** | `324/5208` (`0.06177`) | **`306/5208` (`0.05813`)** | **`-18` errors (`-5.6%`)** |
| **Conversation (`test_conv`, `+0.5s`)** | `21.01%` *(raw `32.29%`)* | **`19.51%`** *(raw **`25.02%`**)* | **`-1.50%` sym / `-7.27%` raw** |
| **Conversation (`test_conv`, `+0.5s` + hints)** | `20.39%` *(raw `31.25%`, `0` dfp)* | **`18.89%`** *(raw **`24.80%`**, `0` dfp)* | **`-1.50%` sym / `-6.45%` raw** |
| **Real VN Coding (`test_coding`, `auto`)** | `8.14%` | **`7.71%`** | **`-0.43%`** |
| **Spoken Coding Prompts (`auto`, no hints)** | `13.56%` *(75.86% kw)* | **`9.52%`** *(**82.76%** kw)* | **`-4.04%` / `+6.90%` kw** |
| **Spoken Coding Prompts (`auto` + hints)** | `4.76%` *(raw `6.06%`)* | `5.19%` *(raw **`5.19%`**)* | **`-0.87%` raw** |
| **Other Non-VN Accents (`test_other_accents`)** | `10.56%` | `10.61%` | `+0.05%` |
| **Read Fiction (`test_read_tlv`, 1 spk)** | **`13.56%`** | `14.83%` | `+1.27%` *(Base `20.11%`)* |
| **Read Multi (`test_read_multi`, 19 clips)** | **`7.42%`** | `8.83%` | `+1.41%` *(Base `9.72%`)* |

### 2. PyTorch FP16 Parent Ablation on Kaggle T4 x2 (`language=None`)

| Split / Mode | Base `Qwen3-ASR-1.7B` | v5 (`v5_real_only`) | v6 Parent A (`r16`) | v6 Parent B (`r24+mlp`) |
|---|---:|---:|---:|---:|
| `test_read_tlv` (`auto`) | 20.11% *(99.4% EN)* | **12.86%** | 13.58% | 14.78% |
| `test_read_multi` (`auto`) | 9.72% | **6.54%** | 8.48% | 8.83% |
| `test_conv` (`auto`) | 18.47% *(98.9% EN)* | 18.92% *(raw 31.55%)* | 18.20% *(raw 25.02%)* | **17.75%** *(raw 24.35%)* |
| `test_conv` (`auto` + hints) | 18.65% *(95.8% EN)* | 19.37% | 18.65% | **17.84%** *(0 dfp)* |
| `test_coding` (`auto`) | 9.01% | 8.74% | **8.14%** | 9.55% |
| `test_other_accents` (`auto`) | 10.73% *(99.5% EN)* | 10.34% | **10.23%** | 10.28% |
| `test_spoken_prompts` (`auto`, no hints) | **8.95%** | 11.54% *(75.93% kw)* | 10.82% *(80.09% kw)* | 9.96% *(81.02% kw)* |
| `test_spoken_prompts` (`auto` + hints) | **5.05%** *(97.2% EN, 90.74% kw)* | 5.20% *(raw 6.49%, 90.28% kw)* | 5.63% *(**91.20%** kw, `cache 5/6`)* | 5.34% *(**91.20%** kw)* |

---

## Iteration Progression (Disjoint Splits Only)

| Version | Architecture & Key Change | `test_read_tlv` | `test_conv` *(sym / raw)* | Spoken Prompts (`auto` w/ hints) |
|---|---|---:|---:|---:|
| **Base `1.7B`** | Pretrained baseline (`auto`, PyTorch FP16) | 20.11% | 18.47% / 22.64% *(98.9% EN)* | 5.05% *(97.2% EN)* |
| **v1** | Top-8 audio + top-8 LLM on raw unpunctuated text (`3.7h`) | 14.04%\* | 19.37%\* *(commas collapsed)* | — |
| **v3** | All-24 audio + proj1/2 (`7.16M`, frozen LLM), `10.9h / 100 spk` | 11.30%\*\* | 18.83% *(commas 3.23/100w)* | 85.0% kw |
| **v4** | Hybrid audio (`r=16`) + upper-LLM (`r=8` `L16..27`, `8.54M`) | 13.22% | 21.17% *(D=118)* | 87.50% kw |
| **v5** | Audited 503 YT labels + Band 4.0–5.5 IELTS + EdAcc L1s + language tag | **12.86%** *(GGUF 13.56%)* | 18.74% / 31.40% *(GGUF 21.01% / 32.29%)* | 90.28% kw *(raw 6.49%, 100% EN)* |
| **v6 (Released)** | **Clean modern EN anchor + 2.5× VN-Tech + faithful targets + exact LoRA soup (`r16` + `r24+mlp`)** | 13.58%–14.78% *(GGUF 14.83%)* | **17.75%–18.20% / 24.35%** *(GGUF **19.51% / 25.02%**, **18.89%** w/ hints)* | **91.20% kw** *(raw **5.19%**, 100% EN)* |

*\*v1 evaluated on `nofill_wer` (`forced_en`); \*\*v3 oversampled L2-ARCTIC read prose 3× and collapsed conversational commas.*

---

## Key Engineering Findings

1. **Clean Modern English Anchor + Faithful Targets Fix Clear-Speech Forgetting & Over-Deletion:**
   Forensic error analysis of v5 showed clear speakers (`EDACC-C58-B`, `SPROMPT-south_f`) regressed due to 0% clean modern English anchor data, aggressive stumble deletion (`D=102 → 112` on `test_conv`), and forced digit rewriting (`"3 subagents"`). Adding ~16%/epoch clean modern English (`EdAcc-CleanAnchor` + `Clean-Tech-Anchor`), removing destructive target rewrites, and dropping 45 non-English VN-Tech clips via `BaseQwen` `language=None` cut raw conversational WER by **`-7.27%`** in Echo GGUF and restored natural English output.
2. **Exact Linear LoRA Weight Soup (`0.50 × v6_r16 + 0.50 × v6_r24_mlp`):**
   Combining two diverse pure-v6 runs (`r=16` ep3 + `r=24` mid-LLM+MLP EMA with WiSE-FT `0.90`) in exact merged weight space (`scripts/build_v6_soup.py`, `max_abs_err = 7.52e-7`) beat **both** parents and v5 across every zero-leakage validation bucket (`306` vs `317` / `321` / `324` errors) at **zero extra inference latency or VRAM** once merged into GGUF.
3. **Quantization Precision A/B/C/D on Vulkan GGUF (`Q5_K_M` vs `Q8_0` vs `F16`):**
   Evaluating 4 precision levels of v6 directly in Echo's `llama-server.exe` across 4,156 words proved `Q5_K_M` text + `Q8_0` audio (`1,539 MB`) stays within `0.05%` (`2` words) of lossless `F16 + F16` (`3,900 MB`) while running **`38%` faster** (`676 ms` vs `932 ms`).
4. **Real-Speech Gate Still Holds (Zero Synthetic TTS):**
   v5's controlled ablation proved `10%` VieNeu-TTS coding data hurt real speech by `+31` errors; v6 stayed **100% real human speech** and gained `+6.9%` unhinted coding prompt keyword accuracy solely from real SWE talks + clean anchors.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Transcribe an audio file (auto-downloads v6 adapter from Hugging Face)

```bash
python src/transcribe.py path/to/clip.wav
python src/transcribe.py path/to/clip.wav --base  # compare against base model
```

### 3. Launch the local desktop dictation GUI

```bash
python src/dictate_app.py
```

### 4. Reproduce training, LoRA soup, clip review, or evaluation

```bash
# Train v6 parallel ablation (Kaggle T4 x2 or local CPU smoke test)
python src/train.py --data path/to/vi_english17_v6_raw.parquet --model Qwen/Qwen3-ASR-1.7B --out outputs/v6

# Build exact linear LoRA weight soup from both v6 variants
python scripts/build_v6_soup.py \
  --part outputs/v6/v6_balanced_r16/adapter=0.50 \
  --part outputs/v6/v6_deep_r24_mlp/adapter=0.50 \
  --out outputs/v6/v6_soup_pure

# Open local browser listening/correction UI
python src/review_clips.py

# Compare predictions offline
python src/evaluate.py --base results/base_conv.json --adapted results/adapted_conv.json
```

---

## Repository Structure

```text
├── src/
│   ├── train.py              # v6 parallel ablation trainer (clean anchor, EMA, WiSE-FT, 6-split suite)
│   ├── evaluate.py           # Offline WER, filler-free WER, per-speaker & punctuation evaluator
│   ├── transcribe.py         # Standalone CLI loading braces157/qwen3-asr-1.7b-vietnamese-english-v6
│   ├── dictate_app.py        # Local Tkinter dictation app (0.5s tail pad, auto lang, agentic hints, A/B toggle)
│   └── review_clips.py       # Local zero-dep browser UI to listen & hand-verify audio transcripts
├── scripts/
│   ├── prepare_dataset.py    # Clean dataset assembler, CMU ARCTIC punctuator, EdAcc splitter, leak checker
│   ├── harvest_consensus.py  # Dual-ASR consensus alignment harvester
│   └── build_v6_soup.py      # Exact linear PEFT LoRA weight-soup merger (max_abs_err < 1e-6)
├── results/
│   ├── metrics_v1.json .. metrics_v5.json  # Historical v1–v5 run metrics
│   ├── metrics_v6.json                     # Verified v6 PyTorch FP16 parallel ablation metrics
│   └── metrics_v6_echo_gguf.json           # Echo Vulkan GGUF val, 6-split test & quantization A/B/C/D metrics
├── assets/
│   └── wer_progression.svg   # v6 vs v5 Echo GGUF real-world benchmark chart
├── CREDITS.txt               # Data source attribution & noncommercial licensing details
└── requirements.txt          # Pinned Python dependencies
```

---

## License & Attribution

- **Source code:** [MIT License](LICENSE).
- **Adapter weights:** **CC BY-NC-SA 4.0** (noncommercial only, inherited from upstream research corpora). See [CREDITS.txt](CREDITS.txt).
