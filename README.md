# Qwen3-ASR 1.7B — Vietnamese-Accented English

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Hugging%20Face-v3%20LoRA%20Adapter-yellow)](https://huggingface.co/braces157/qwen3-asr-1.7b-vietnamese-english-v3)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen3--ASR--1.7B-blue)](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-lightgrey.svg)](CREDITS.txt)

End-to-end training pipeline, evaluation suite, and local desktop dictation tool for adapting [**Qwen3-ASR-1.7B**](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) to **Vietnamese-accented English** on free Kaggle Tesla T4 GPUs.

By adapting **only the 24-layer audio encoder (`audio_tower`) and multimodal projector (`proj1`, `proj2`)** (`7.16M` trainable parameters, `0.35%` of the model) while keeping the **1.7B Qwen LLM decoder 100% frozen**, v3 cuts read-speech word error rate by **43.9%**, reduces overall word errors by **23.5%**, and restores terminal punctuation and read-speech commas (`5.4` vs Base `5.8` commas/100w; conversational commas dropped from `10.4 → 3.2`/100w and are being fixed in v4).

![WER Progression Base to v3](assets/wer_progression.svg)

---

## Key Engineering Findings

| Iteration | Architecture & Data | Read WER *(no fillers)* | Conv WER *(no fillers)* | Overall WER *(2,644 words)* | Commas/100w *(Read / Conv)* |
|---|---|---:|---:|---:|---:|
| **Base `Qwen3-ASR-1.7B`** | Pretrained baseline | 20.21% (285) | 18.23% (225) | 19.29% (510) | 5.8 / 10.4 |
| **v1** | Top-8 audio + top-8 LLM LoRA (`r=8`, 720K params) · 3.71h / 53 spk | 14.04% (198) | 19.37% (239) | 16.53% (437) | 0.2 / 0.0 *(collapsed)* |
| **v2** | All-24 `audio_tower` + `proj1/2` LoRA (`r=16`, 7.16M params, **frozen LLM**) · 8.94h / 80 spk | 11.56% (163) | 18.96% (234) | 15.02% (397) | — / 4.6 |
| **v3 Ep2** | Same arch + native T4 FP16 + heavy-accent IELTS upsampling · **10.88h / 100 spk** | 12.13% (171) | **18.23% (225)** | 14.98% (396) | — |
| **v3 Ep3 (Released)** | **10.88h / 100 spk** · 1,425 steps · 89.6 min on T4 | **11.35% (160)** | 18.64% (230) | **14.75% (390)** | **5.4 / 3.2** |

### Why v1 failed on conversational speech — and how v2/v3 fixed it
1. **Root-cause diagnosis of v1:** Raw WER on v1 appeared to drop on conversational speech (`22.57% → 21.31%`), but filler-free scoring exposed the illusion — once `uh`/`um` tokens were excluded, v1 actually **regressed** (`18.31% → 19.37%`) and collapsed punctuation (`95/95 → 0/95`). Fine-tuning LLM decoder layers on unpunctuated, filler-heavy transcripts shifted output style instead of fixing acoustics.
2. **Freeze the LLM, expand acoustic capacity 10×:** Moving LoRA (`r=16, alpha=32`) to all 24 `audio_tower` layers (`q/k/v/out_proj`, `fc1`, `fc2`) plus `proj1`/`proj2` (`7.16M` params) while freezing the 28-layer LLM restored terminal punctuation across all 255 clips and read commas (`5.4` vs `5.8`/100w), eliminated early-EOS truncations, and kept the LLM's programming vocabulary intact *(conversational commas still dropped `10.4 → 3.2`/100w due to sparser commas in training targets)*.
3. **Clean data scaling (`3.71h → 10.88h`, `53 → 100` Vietnamese speakers):**
   - Paired L2-ARCTIC with official human-punctuated CMU ARCTIC prompts.
   - Unlocked full EdAcc training audio by word-aligning and splitting >14s turns, stripping event tags and hesitation fillers while preserving every lexical word.
   - Built a **dual-ASR consensus harvester** (`scripts/harvest_consensus.py`) requiring exact word-for-word agreement between captions and an independent Conformer-TDT model (Parakeet-Unified-0.6B) across 47 Vietnamese TEDx talks, Band 4.5–8.5 IELTS speaking mocks, and developer interviews.
4. **Native T4 FP16 auto-probe (`2.4×` speedup):** Tesla T4 (SM 7.5) emulates `bfloat16` in software (`~10.9s/step`). Probing native FP16 Tensor Core stability at startup cut 3-epoch training from `209 min` (v2) to **`89.6 min`** (v3) with `0` skipped steps.

### Per-Speaker Breakdown (255 Unseen Clips, 5 Held-Out Speakers)

Strict leakage verification confirms **zero speaker, audio-hash, or normalized sentence overlap** between training and evaluation.

| Speaker | Split | Base WER *(no fillers)* | v1 WER | v3 WER | Delta vs Base |
|---|---|---:|---:|---:|---:|
| `TLV` (L2-ARCTIC) | Read (160 clips) | 20.21% | 14.04% | **11.35%** | **-8.86%** |
| `EDACC-C67-A` | Conversation | 25.82% | 30.99% | **23.94%** | **-1.88%** |
| `EDACC-C58-B` | Conversation | 11.04% | 10.43% | 11.04% | 0.00% |
| `EDACC-C67-B` | Conversation | 11.01% | 11.01% | 12.17% | +1.16% |
| `EDACC-C58-A` | Conversation | 27.43% | 28.86% | 28.86% | +1.43% |

### Qualitative Examples (Held-Out Clips)

| Clip | Ground Truth | Base `Qwen3-ASR-1.7B` | **v3 Adapter** |
|---|---|---|---|
| `TLV-arctic_b0282` | `Some of the smaller veins had doubtless been ruptured` | `Shum up the smaller veins. Had Davlish been ruptured.` | **`Some of the smaller veins had doubtless been ruptured.`** |
| `EDACC-C67-A-1035` | `then uh spend uh all day uh in uh uh playing w with water and uh playing uh football` | `Can spend our own time in playing with water and playing football.` | **`Can spend all day in playing with water and playing football.`** |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Transcribe an audio file (auto-downloads adapter from Hugging Face)

```bash
python src/transcribe.py path/to/clip.wav
python src/transcribe.py path/to/clip.wav --base  # compare against base model
```

### 3. Launch the local desktop dictation GUI

```bash
python src/dictate_app.py
```

Features:
- Push-to-talk local recording (`sounddevice` + `soxr` 16 kHz resampling)
- One-click **Base vs. v3 Adapter** toggle on the same recording (`disable_adapter()`)
- Editable **developer vocabulary hints** passed to Qwen3-ASR's native `context` biasing
- Optional local **Save example** button for building a private personal fine-tuning set

### 4. Reproduce training or evaluation

```bash
# Train v3 LoRA adapter (auto-detects Kaggle GPU or local CPU smoke test)
python src/train.py --data path/to/vi_english17_v3.parquet --model Qwen/Qwen3-ASR-1.7B --out outputs/v3

# Compare predictions offline (raw WER, filler-free WER, per-speaker breakdown, punctuation)
python src/evaluate.py --base results/base_conv.json --adapted results/adapted_conv.json
```

---

## Repository Structure

```text
├── src/
│   ├── train.py              # v3 audio-tower + projector LoRA trainer (FP16 auto-probe, SpecAugment, speed/noise aug)
│   ├── evaluate.py           # Offline WER, filler-free WER, per-speaker & punctuation evaluator
│   ├── transcribe.py         # Standalone CLI loading braces157/qwen3-asr-1.7b-vietnamese-english-v3
│   └── dictate_app.py        # Local Tkinter desktop dictation helper with context biasing & A/B toggle
├── scripts/
│   ├── prepare_dataset.py    # Clean dataset assembler, CMU ARCTIC punctuator, EdAcc splitter, leak checker
│   └── harvest_consensus.py  # Dual-ASR consensus alignment harvester (captions + Parakeet-Unified-0.6B)
├── results/
│   ├── metrics_v1.json       # Verified v1 run metrics
│   ├── metrics_v2.json       # Verified v2 run metrics
│   ├── metrics_v3.json       # Verified v3 run metrics
│   └── splits_v3.json        # Dataset composition summary (10.88h / 100 speakers)
├── assets/
│   └── wer_progression.svg   # Benchmark chart
├── CREDITS.txt               # Data source attribution & noncommercial licensing details
└── requirements.txt          # Pinned Python dependencies
```

---

## License & Attribution

- **Source code:** [MIT License](LICENSE).
- **Trained LoRA weights** ([braces157/qwen3-asr-1.7b-vietnamese-english-v3](https://huggingface.co/braces157/qwen3-asr-1.7b-vietnamese-english-v3)): **CC BY-NC-SA 4.0** (noncommercial research use only) due to upstream corpora licenses (L2-ARCTIC, GMU Speech Accent Archive, Silencio, EdAcc). See [`CREDITS.txt`](CREDITS.txt).
