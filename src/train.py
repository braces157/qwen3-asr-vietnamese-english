"""V6 End-to-End Pipeline for Qwen3-ASR-1.7B Vietnamese & Non-Native English (Kaggle T4 x2).

Directly fixes all 5 empirically proven bottlenecks found in forensic v5 audit:
1. Clean Modern English Anchor (~16% of epoch: EdAcc-CleanAnchor + Clean-Tech-Anchor) to eliminate
   clear-speech & coding forgetting (v5 regressed SPROMPT-south_f 10.39%->18.61% & EDACC-C58-B 11.03%->16.37%).
2. Massive Real Accented SWE/Coding Expansion (10+ new real VN/accented SWE talks + 7 clear modern
   agentic/coding talks -> 100% real human voices, zero synthetic TTS).
3. Faithful Acoustic Targets: REMOVES forced normalize_numbers_to_digits() (no more "1 new director" /
   "3 subagents") and REMOVES destructive clean_stumbles() (stops +137 deletion explosion on test_conv);
   also recovers heavy-accent VN clips via Whisper<->BaseQwen dual-teacher consensus + drops non-English leaks.
4. Multi-Domain Real Val Gate (val_vn + val_conv + val_clean_tech) + Parallel T4 x2 Architectural Ablation:
   - Variant A (cuda:0): v6_balanced_r16_ema — audio r=16 + upper LLM layers[16..27] attn r=8, gentler LRs
     (6.0e-5 / 1.5e-5), label_smoothing=0.02, CPU EMA (decay=0.992), plus minimal-pair distractor hints.
   - Variant B (cuda:1): v6_deep_r24_mid_mlp_ema — audio r=24 + mid/upper LLM layers[12..27] attn r=8 +
     upper MLP layers[20..27] gate/up/down r=4, gentler LRs (5.5e-5 / 1.2e-5), label_smoothing=0.02, EMA.
5. Stage 2.5 Exact WiSE-FT Base-Interpolation Sweep (scales {0.80, 0.90, 1.00} on best/EMA checkpoint)
   selected strictly on multi-domain val before untouched 6-split symmetric test evaluation.
"""
import argparse
import collections
import io
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

KAGGLE = Path("/kaggle/working").is_dir()
if KAGGLE and os.environ.get("V6_DEPS_INSTALLED") != "1":
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "qwen-asr==0.0.6"])
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==4.57.6", "peft==0.18.1", "accelerate==1.12.0",
        "nagisa==0.2.11", "librosa>=0.10", "jiwer==4.0.0", "soundfile", "soxr",
    ])
    os.environ["V6_DEPS_INSTALLED"] = "1"

os.environ.update(
    HF_HUB_DISABLE_XET="1",
    TOKENIZERS_PARALLELISM="false",
    USE_TF="0",
    USE_FLAX="0",
    HF_HUB_DOWNLOAD_TIMEOUT="180",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from qwen_asr import Qwen3ASRModel

logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)

BASE = "Qwen/Qwen3-ASR-1.7B"
REV = "7278e1e70fe206f11671096ffdd38061171dd6e5"
WHISPER_ID = "openai/whisper-large-v3-turbo"
SEED = 2027
EPOCHS = 3
WEIGHT_DECAY = 0.015
LABEL_SMOOTHING = 0.02
EMA_DECAY = 0.992

FILLERS = {"uh", "um", "ah", "er", "hmm", "mm", "mhm", "uhh", "umm", "hm"}
DANGLING_END = {
    "and", "but", "so", "or", "because", "the", "a", "an", "to", "of", "in",
    "with", "that", "which", "for", "at", "by", "from", "into", "if", "when",
    "while", "although", "though", "as", "than", "my", "your", "his", "her", "our", "their",
    "until", "however", "therefore", "moreover", "furthermore", "besides", "whether",
}
CUT_CLAUSE_END_RE = re.compile(
    r"(?:\b(?:when|if|that|because|which|while|although|though|since|until|unless|where|who|so|and|but|or)\s+"
    r"(?:i|we|you|they|he|she|it|my|our|your|is|are|was|were|can|will|would|could|should)"
    r"|\b(?:is just like|based on|for example|such as|in order to|trying to|want to|going to|have to|need to|can actually|basically train|don't have enough))\s*[.?!]$",
    re.I,
)

CODING_DISTRACTORS = [
    "T3 Code", "Echo", "subagent", "subagents", "spin up a subagent", "delegate", "orchestrator",
    "worktree", "handoff", "context window", "system prompt", "tool call", "MCP server", "slash command",
    "investigate the cause", "root cause", "reproduce", "add a feature", "refactor", "wire up",
    "smoke test", "regression test", "code review", "open a PR", "pull request", "merge conflict",
    "rebase", "branch", "sidebar", "thread", "parse", "pass", "file path", "patch", "cache", "catch",
    "build failed", "loading state", "edge case", "race condition", "stack trace", "rollback",
    "fallback", "hotfix", "TypeScript", "JavaScript", "Python", "React", "Next.js", "Node.js",
    "npm", "pnpm", "GitHub", "PostgreSQL", "Docker", "Kubernetes", "GraphQL", "Terraform", "Prisma",
    "Redis", "gRPC", "Zustand", "API", "middleware", "webhook", "async", "localhost", "JSON", "SQL",
    "CLI", "endpoint", "ngTemplateOutlet", "Angular", "PyTorch", "ONNX", "LoRA", "FastAPI",
]

# Minimal-pair distractors mixed into training hints so the model learns to trust acoustics
# even when BOTH sides of a minimal pair appear in Echo's hint list!
MINIMAL_PAIR_HINTS = [
    ("cache", "catch"), ("parse", "pass"), ("path", "patch"), ("can't", "can"),
    ("build", "bill"), ("test", "task"), ("thread", "read"), ("branch", "bench"),
]

# Identical to v5 for strict apples-to-apples test comparison!
CODING_EVAL_HINTS = (
    "subagent, subagents, spin up a subagent, delegate, orchestrator, worktree, context window, "
    "system prompt, tool call, MCP server, investigate the cause, root cause, reproduce, "
    "add a feature, refactor, wire up, smoke test, regression test, code review, pull request, "
    "merge conflict, rebase, branch, sidebar, thread, cache, stale, patch, parse, file path, "
    "build failed, loading state, edge case, race condition, rollback, fallback, hotfix, "
    "Angular, TypeScript, JavaScript, ngTemplateOutlet, HTML, CSS, React, Next.js, "
    "Python, PyTorch, API, backend, frontend, database, PostgreSQL, SQL, Docker, Kubernetes, "
    "AI, LLM, machine learning, explainable AI, data-centric, pipeline, deployment, QA, "
    "testing, unit test, debugging, middleware, webhook, GraphQL, OAuth, Prisma, "
    "Redis, gRPC, Terraform, Zustand, microservice, schema, migration, GitHub"
)
CODING_DISTRACTOR_PROBES = [
    "subagent", "worktree", "ngTemplateOutlet", "PostgreSQL", "Kubernetes",
    "GraphQL", "Terraform", "Zustand", "Prisma", "gRPC", "webhook",
]

ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
ONE_PRONOUN_PREV = {"this", "that", "the", "a", "an", "each", "every", "another", "other", "my", "your", "his", "her", "no", "any", "which", "big", "small", "good", "bad", "new", "old", "last", "first", "next", "only"}
ONE_PRONOUN_NEXT = {"of", "who", "that", "which", "is", "was", "thing", "day", "more", "time", "person", "hand"}

OUT = Path("/kaggle/working" if KAGGLE else "run17_v6/smoke")
OUT.mkdir(exist_ok=True, parents=True)
LOAD_LOCK = threading.Lock()


def normalize(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("\u2019", "'")).split())


def normalize_nofill(s: str) -> str:
    return " ".join(w for w in normalize(s).split() if w not in FILLERS)


def normalize_numbers_to_digits(text: str) -> str:
    """Used ONLY inside symmetric eval scoring (NEVER to corrupt training targets!)."""
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        raw = tokens[i]
        m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z-]+)([^A-Za-z0-9]*)$", raw)
        if not m:
            out.append(raw); i += 1; continue
        pre, core, post = m.groups()
        low = core.lower()
        if "-" in low:
            parts = low.split("-")
            if len(parts) == 2 and parts[0] in TENS and parts[1] in ONES and 1 <= ONES[parts[1]] <= 9:
                out.append(f"{pre}{TENS[parts[0]] + ONES[parts[1]]}{post}"); i += 1; continue
        if low in TENS and not post and i + 1 < len(tokens):
            m2 = re.match(r"^()([A-Za-z]+)([^A-Za-z0-9]*)$", tokens[i + 1])
            if m2 and m2.group(2).lower() in ONES and 1 <= ONES[m2.group(2).lower()] <= 9:
                out.append(f"{pre}{TENS[low] + ONES[m2.group(2).lower()]}{m2.group(3)}"); i += 2; continue
            out.append(f"{pre}{TENS[low]}{post}"); i += 1; continue
        if low in TENS:
            out.append(f"{pre}{TENS[low]}{post}"); i += 1; continue
        if low in ONES:
            if low == "one":
                prev_w = re.sub(r"[^a-z]", "", out[-1].lower()) if out else ""
                next_w = re.sub(r"[^a-z]", "", tokens[i + 1].lower()) if i + 1 < len(tokens) else ""
                if prev_w in ONE_PRONOUN_PREV or next_w in ONE_PRONOUN_NEXT or (i == 0 and next_w == "of"):
                    out.append(raw); i += 1; continue
            val = ONES[low]
            if not post and i + 1 < len(tokens):
                m2 = re.match(r"^()([A-Za-z]+)([^A-Za-z0-9]*)$", tokens[i + 1])
                if m2 and m2.group(2).lower() in ("hundred", "thousand"):
                    mult = 100 if m2.group(2).lower() == "hundred" else 1000
                    out.append(f"{pre}{val * mult}{m2.group(3)}"); i += 2; continue
            out.append(f"{pre}{val}{post}"); i += 1; continue
        out.append(raw); i += 1
    return " ".join(out)


def clean_stumbles_eval(text: str) -> str:
    """Used ONLY inside symmetric eval scoring (mirrors v5 exactly for apples-to-apples metrics)."""
    text = text.replace("*", "")
    words = [w for w in text.split() if re.sub(r"[^a-z']", "", w.lower().replace("\u2019", "'")) not in FILLERS]
    d1 = []
    for w in words:
        nw = re.sub(r"[^a-z0-9']", "", w.lower().replace("\u2019", "'"))
        pnw = re.sub(r"[^a-z0-9']", "", d1[-1].lower().replace("\u2019", "'")) if d1 else ""
        if nw and nw == pnw:
            if re.search(r"[.,?!]$", w) and not re.search(r"[.,?!]$", d1[-1]):
                d1[-1] += w[-1]
            continue
        d1.append(w)
    d2, i = [], 0
    while i < len(d1):
        if i + 3 < len(d1):
            a1, a2 = re.sub(r"[^a-z0-9']", "", d1[i].lower()), re.sub(r"[^a-z0-9']", "", d1[i + 1].lower())
            b1, b2 = re.sub(r"[^a-z0-9']", "", d1[i + 2].lower()), re.sub(r"[^a-z0-9']", "", d1[i + 3].lower())
            if a1 and a2 and a1 == b1 and a2 == b2 and not re.search(r"[.?!]$", d1[i + 1]):
                d2.extend([d1[i], d1[i + 1]]); i += 4; continue
        d2.append(d1[i]); i += 1
    return " ".join(d2)


def clean_fillers_train(text: str) -> str:
    """Gentle training-target cleanup: strip ONLY pause fillers (uh/um/ah/er/hmm) & stray asterisks.
    Preserves real words and natural English number spelling so the decoder never learns deletion bias!"""
    text = text.replace("*", "")
    words = [
        w for w in text.split()
        if re.sub(r"[^a-z']", "", w.lower().replace("\u2019", "'")) not in FILLERS
    ]
    out = " ".join(words)
    out = re.sub(r"\s+([.,?!;:])", r"\1", out)
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    return out


def normalize_sym_clean(s: str) -> str:
    return normalize_nofill(normalize_numbers_to_digits(clean_stumbles_eval(s)))


def copy_punctuation_from_teacher(target_text: str, teacher_text: str) -> str:
    if not target_text.strip() or not teacher_text.strip():
        return target_text
    t_toks = target_text.split()
    q_toks = teacher_text.split()
    t_norm = [re.sub(r"[^a-z0-9']", "", w.lower().replace("\u2019", "'")) for w in t_toks]
    q_norm = [re.sub(r"[^a-z0-9']", "", w.lower().replace("\u2019", "'")) for w in q_toks]
    sm = SequenceMatcher(None, t_norm, q_norm, autojunk=False)
    out = list(t_toks)
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            if t_norm[i + k]:
                cand = q_toks[j + k]
                if i + k == len(t_toks) - 1 and t_toks[-1][-1] in ".?!" and cand[-1] not in ".?!":
                    cand = re.sub(r"[,;:]+$", "", cand) + t_toks[-1][-1]
                if i + k == 0 and t_toks[0][0].isupper() and cand and cand[0].islower():
                    cand = cand[0].upper() + cand[1:]
                out[i + k] = cand
    return " ".join(out)


def is_clean_complete_sentence(text: str, strict_start: bool = True) -> bool:
    s = text.strip()
    if not s or "<|" in s:
        return False
    words = s.split()
    if len(words) < 3 or len(words) > 95:
        return False
    if s[-1] not in ".?!":
        return False
    last_w = re.sub(r"[^a-z']", "", words[-1].lower())
    if last_w in DANGLING_END:
        return False
    if CUT_CLAUSE_END_RE.search(s):
        return False
    if strict_start:
        first_alpha = next((c for c in s if c.isalpha()), "")
        if first_alpha and first_alpha.islower():
            return False
    return True


def punct_metrics(preds: list[str]) -> dict:
    words = sum(len(p.split()) for p in preds)
    c = sum(p.count(",") for p in preds)
    q = sum(p.count("?") for p in preds)
    d = sum(p.count(".") for p in preds)
    return dict(
        words=words,
        commas_100w=round(c / max(1, words) * 100, 2),
        qmarks_100w=round(q / max(1, words) * 100, 2),
        periods_100w=round(d / max(1, words) * 100, 2),
        commas=c, qmarks=q, periods=d,
    )


# =============================================================================
# ACOUSTIC AUGMENTATIONS (speed, 0-1s edge silence, mild room reverb/fan/kb, peak-safe)
# =============================================================================
def add_synthetic_reverb(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    rt60 = rng.uniform(0.14, 0.42)
    ir_len = int(rt60 * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    decay = np.exp(-6.9077 * t / rt60)
    ir = np_rng.normal(0.0, 1.0, size=ir_len).astype(np.float32) * decay * 0.12
    ir[0] = 1.0
    for _ in range(5):
        tap = int(rng.uniform(0.010, 0.075) * sr)
        if tap < ir_len:
            ir[tap] += rng.uniform(0.15, 0.38) * rng.choice([-1.0, 1.0])
    ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-6)
    wet = rng.uniform(0.12, 0.32)
    n_fft = 1 << (len(y) + ir_len - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(y, n_fft) * np.fft.rfft(ir, n_fft), n_fft)[:len(y)].astype(np.float32)
    out = (1.0 - wet) * y + wet * conv
    peak = float(np.max(np.abs(out))) + 1e-6
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out


def add_fan_ac_noise(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    n = len(y)
    white = np_rng.normal(0.0, 1.0, size=n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    beta = rng.uniform(0.6, 1.3)
    scale = 1.0 / np.maximum(freqs, 20.0) ** (beta / 2.0)
    noise = np.fft.irfft(np.fft.rfft(white) * scale, n=n).astype(np.float32)
    if rng.random() < 0.5:
        t = np.arange(n, dtype=np.float32) / sr
        f0 = rng.choice([50.0, 60.0])
        hum = (0.3 * np.sin(2 * math.pi * f0 * t) + 0.15 * np.sin(2 * math.pi * 2 * f0 * t)).astype(np.float32)
        noise = noise / (np.std(noise) + 1e-6) + hum * rng.uniform(0.1, 0.35)
    sig_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-6
    noise_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-6
    snr_db = rng.uniform(14.0, 27.0)
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (y + noise * (target_n_rms / noise_rms)).astype(np.float32)


def add_keyboard_clicks(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    out = y.copy()
    sig_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-6
    for _ in range(rng.randint(2, 6)):
        clen = int(rng.uniform(0.008, 0.022) * sr)
        if len(out) <= clen + 100:
            continue
        pos = rng.randint(0, len(out) - clen - 1)
        env = np.exp(-np.linspace(0.0, 7.0, clen, dtype=np.float32))
        click = np_rng.normal(0.0, 1.0, size=clen).astype(np.float32) * env
        click[1:] = click[1:] - 0.7 * click[:-1]
        click = click / (np.max(np.abs(click)) + 1e-6) * sig_rms * rng.uniform(0.25, 0.85)
        out[pos:pos + clen] += click
    return out


def pad_edge_silence(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    max_add = max(0, sr * 29 - len(y))
    if max_add < int(0.1 * sr):
        return y
    pre_s = rng.uniform(0.0, min(0.8, max_add / (2 * sr)))
    post_s = rng.uniform(0.1, min(1.0, (max_add / sr) - pre_s))
    n_pre = int(pre_s * sr)
    n_post = int(post_s * sr)
    if n_pre == 0 and n_post == 0:
        return y
    if rng.random() < 0.5:
        pre = np.zeros(n_pre, dtype=np.float32)
        post = np.zeros(n_post, dtype=np.float32)
    else:
        pre = np_rng.normal(0.0, 1.5e-4, size=n_pre).astype(np.float32)
        post = np_rng.normal(0.0, 1.5e-4, size=n_post).astype(np.float32)
    return np.concatenate([pre, y, post]).astype(np.float32, copy=False)


def augment_wave(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    speed = rng.choice([0.92, 1.0, 1.0, 1.08])
    if speed != 1.0:
        y2 = soxr.resample(y, 16000, int(round(16000 / speed)))
        if 8000 <= len(y2) <= 16000 * 28:
            y = y2.astype(np.float32, copy=False)
    if rng.random() < 0.75:
        y = pad_edge_silence(y, rng, np_rng)
    if rng.random() < 0.30:
        y = add_synthetic_reverb(y, rng, np_rng)
    if rng.random() < 0.35:
        y = add_fan_ac_noise(y, rng, np_rng)
    if rng.random() < 0.20:
        y = add_keyboard_clicks(y, rng, np_rng)
    peak = float(np.max(np.abs(y))) + 1e-6
    gain_db = rng.uniform(-9.0, 3.5)
    safe_scale = min(10.0 ** (gain_db / 20.0), 0.92 / peak)
    return (y * safe_scale).astype(np.float32, copy=False)


def apply_spec_augment(feats, feat_mask, rng):
    feats = feats.clone()
    B, F_dim, T = feats.shape
    for b in range(B):
        valid_t = int(feat_mask[b].sum().item()) if feat_mask is not None else T
        if valid_t < 20:
            continue
        fill = feats[b, :, :valid_t].mean()
        for _ in range(2):
            f_w = rng.randint(0, min(14, F_dim // 4))
            if f_w > 0:
                f0 = rng.randint(0, F_dim - f_w)
                feats[b, f0:f0 + f_w, :valid_t] = fill
        max_tw = max(1, min(32, int(valid_t * 0.06)))
        for _ in range(2):
            t_w = rng.randint(0, max_tw)
            if t_w > 0 and valid_t > t_w:
                t0 = rng.randint(0, valid_t - t_w)
                feats[b, :, t0:t0 + t_w] = fill
    return feats


STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "have", "were", "been", "they",
    "them", "their", "there", "what", "when", "where", "which", "would", "could",
    "should", "about", "because", "just", "like", "know", "think", "really", "very",
    "some", "more", "most", "also", "then", "than", "into", "over", "only", "your",
    "you're", "don't", "didn't", "can't", "going", "want", "make", "good", "time",
    "people", "things", "thing", "actually", "maybe", "something", "everything",
}


def make_dynamic_context(text: str, rng: random.Random) -> str:
    if rng.random() >= 0.50:
        return ""
    norm_t = normalize(text)
    toks = [re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w) for w in text.split()]
    cands = list(dict.fromkeys(
        w for w in toks if len(w) >= 4 and w.lower() not in STOPWORDS and not w.isdigit()
    ))
    bigrams = [
        f"{toks[i]} {toks[i + 1]}"
        for i in range(len(toks) - 1)
        if len(toks[i]) >= 3 and len(toks[i + 1]) >= 4
        and toks[i + 1].lower() not in STOPWORDS
        and not toks[i].isdigit() and not toks[i + 1].isdigit()
    ]
    if bigrams and rng.random() < 0.40:
        cands.append(rng.choice(bigrams))
    rng.shuffle(cands)
    chosen = cands[: rng.randint(1, min(4, len(cands)))] if cands else []
    # Mix in minimal-pair distractors when the opposite word is present (teaches acoustic disambiguation!)
    words_set = set(norm_t.split())
    for a, b in MINIMAL_PAIR_HINTS:
        if a in words_set or b in words_set:
            chosen.extend([a, b])
    distractors = [d for d in CODING_DISTRACTORS if d.lower() not in norm_t]
    rng.shuffle(distractors)
    chosen.extend(distractors[: rng.randint(6, 14)])
    chosen = list(dict.fromkeys(chosen))
    rng.shuffle(chosen)
    return ", ".join(chosen)


# =============================================================================
# STAGE 1: INCREMENTAL DUAL-TEACHER PASS (reuses v5 cache + BaseQwen auto-lang filter!)
# =============================================================================
YT_SOURCES = ("VN-IELTS-Student", "VN-IELTS-LowBand", "VN-TEDx", "VN-Tech", "Clean-Tech-Anchor")
EDACC_SOURCES = ("EdAcc", "EdAcc-OtherL1", "EdAcc-CleanAnchor", "Suitcase", "Silencio")


def teacher_worker_whisper(parquet_path_str, out_json_str, gpu_id, cached_preds: dict):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    preds = dict(cached_preds)
    items = []
    for batch in pq.ParquetFile(parquet_path_str).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r["source"] in YT_SOURCES and r["vtt_kind"] not in ("audited_override", "human_verified"):
                if r["id"] not in preds:
                    y, _ = sf.read(io.BytesIO(r["audio"]), dtype="float32")
                    items.append((r["id"], y))
    if not items:
        Path(out_json_str).write_text(json.dumps(preds), encoding="utf-8")
        print(f"[Teacher-Whisper] 100% cache hit ({len(preds)} clips)!", flush=True)
        return
    items.sort(key=lambda x: len(x[1]))
    print(f"[Teacher-Whisper {device}] Transcribing {len(items)} NEW clips ({len(preds)} cached)...", flush=True)
    with LOAD_LOCK:
        proc = AutoProcessor.from_pretrained(WHISPER_ID)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            WHISPER_ID, dtype=torch.float16, low_cpu_mem_usage=True
        ).to(device)
    model.eval()
    t0 = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(items), 8):
            sub = items[i:i + 8]
            inp = proc.feature_extractor(
                [x[1] for x in sub], sampling_rate=16000, return_tensors="pt",
                padding="max_length", truncation=True, return_attention_mask=True,
            )
            feats = inp.input_features.to(device=device, dtype=torch.float16)
            attn = inp.attention_mask.to(device=device)
            gen = model.generate(input_features=feats, attention_mask=attn, language="en", task="transcribe", max_new_tokens=220)
            for (uid, _), txt in zip(sub, proc.batch_decode(gen, skip_special_tokens=True)):
                preds[uid] = txt.strip()
            if (i // 8) % 25 == 0:
                print(f"  [Whisper] {i + len(sub)}/{len(items)} ({time.monotonic()-t0:.0f}s)", flush=True)
    Path(out_json_str).write_text(json.dumps(preds), encoding="utf-8")
    print(f"[Teacher-Whisper] DONE +{len(items)} new ({len(preds)} total) in {time.monotonic()-t0:.1f}s", flush=True)


def teacher_worker_base_qwen(parquet_path_str, model_path_str, out_json_str, out_lang_json_str, gpu_id, cached_preds: dict):
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    preds = dict(cached_preds)
    langs = {}
    items = []
    for batch in pq.ParquetFile(parquet_path_str).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r["split"] in ("test_read_tlv", "test_conv", "test_spoken_prompts", "test_other_accents"):
                continue
            if r["source"] in ("L2-ARCTIC", "GMU") or r["vtt_kind"] in ("audited_override", "human_verified"):
                continue
            if r["id"] not in preds:
                y, _ = sf.read(io.BytesIO(r["audio"]), dtype="float32")
                items.append((r["id"], y))
    if not items:
        Path(out_json_str).write_text(json.dumps(preds), encoding="utf-8")
        Path(out_lang_json_str).write_text(json.dumps(langs), encoding="utf-8")
        print(f"[Teacher-BaseQwen] 100% cache hit ({len(preds)} clips)!", flush=True)
        return
    items.sort(key=lambda x: len(x[1]))
    print(f"[Teacher-BaseQwen {device}] Transcribing {len(items)} NEW clips ({len(preds)} cached)...", flush=True)
    with LOAD_LOCK:
        asr = Qwen3ASRModel.from_pretrained(
            model_path_str, dtype=torch.float16, device_map=device,
            attn_implementation="sdpa", max_new_tokens=220, max_inference_batch_size=8,
        )
    t0 = time.monotonic()
    with torch.inference_mode():
        i = 0
        step_i = 0
        while i < len(items):
            bs = 4 if len(items[i][1]) > 16000 * 15 else 8
            sub = items[i:i + bs]
            # Use language=None on new clips so non-English audio contamination is automatically caught!
            res = asr.transcribe(audio=[(x[1], 16000) for x in sub], language=None)
            for (uid, _), r in zip(sub, res):
                preds[uid] = r.text.strip()
                langs[uid] = (r.language or "").strip()
            i += bs
            step_i += 1
            if step_i % 40 == 0:
                print(f"  [BaseQwen] {i}/{len(items)} ({time.monotonic()-t0:.0f}s)", flush=True)
    Path(out_json_str).write_text(json.dumps(preds), encoding="utf-8")
    Path(out_lang_json_str).write_text(json.dumps(langs), encoding="utf-8")
    print(f"[Teacher-BaseQwen] DONE +{len(items)} new ({len(preds)} total) in {time.monotonic()-t0:.1f}s", flush=True)


def run_teacher_fusion(raw_parquet: Path, model_path: str, out_dir: Path, is_kaggle: bool):
    w_json = out_dir / "teacher_whisper.json"
    q_json = out_dir / "teacher_base_qwen.json"
    ql_json = out_dir / "teacher_base_qwen_lang.json"
    w_cached = json.loads(w_json.read_text(encoding="utf-8")) if w_json.exists() else {}
    q_cached = json.loads(q_json.read_text(encoding="utf-8")) if q_json.exists() else {}

    if is_kaggle:
        n_gpus = torch.cuda.device_count()
        print(f"\n=== STAGE 1: INCREMENTAL DUAL-TEACHER PASS (gpus={n_gpus}) ===", flush=True)
        if n_gpus >= 2:
            errs = []
            def run_safe(fn, *a):
                try: fn(*a)
                except Exception as ex: errs.append(ex); raise
            t1 = threading.Thread(target=run_safe, args=(teacher_worker_whisper, str(raw_parquet), str(w_json), 0, w_cached))
            t2 = threading.Thread(target=run_safe, args=(teacher_worker_base_qwen, str(raw_parquet), str(model_path), str(q_json), str(ql_json), 1, q_cached))
            t1.start(); t2.start()
            t1.join(); t2.join()
            if errs:
                raise RuntimeError(f"Teacher pass failed: {errs}")
        else:
            teacher_worker_whisper(str(raw_parquet), str(w_json), 0, w_cached)
            torch.cuda.empty_cache()
            teacher_worker_base_qwen(str(raw_parquet), str(model_path), str(q_json), str(ql_json), 0, q_cached)
            torch.cuda.empty_cache()

    w_preds = json.loads(w_json.read_text(encoding="utf-8")) if w_json.exists() else {}
    q_preds = json.loads(q_json.read_text(encoding="utf-8")) if q_json.exists() else {}
    q_langs = json.loads(ql_json.read_text(encoding="utf-8")) if ql_json.exists() else {}

    groups = collections.defaultdict(list)
    audit = collections.Counter()
    train_texts_by_src = collections.defaultdict(list)

    for batch in pq.ParquetFile(raw_parquet).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            uid = r["id"]
            split = r["split"]
            src = r["source"]
            l1g = r.get("l1_group", "Vietnamese")
            meta = r.get("label", "")
            y, sr = sf.read(io.BytesIO(r["audio"]), dtype="float32")
            assert sr == 16000 and y.ndim == 1

            # Untouched benchmark test splits (100% identical to v5!)
            if split in ("test_read_tlv", "test_conv", "test_spoken_prompts", "test_other_accents"):
                groups[split].append((r["speaker"], uid, r["text"], y, src, l1g, meta))
                continue

            if not is_kaggle:
                txt = r["text"].strip()
                if txt and txt[-1] not in ".?!":
                    txt += "."
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                continue

            if r["vtt_kind"] in ("audited_override", "human_verified"):
                txt = clean_fillers_train(r["text"].strip())
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                if split == "train":
                    train_texts_by_src[src].append(txt)
                audit[f"kept_audited_{split}_{src}"] += 1
                continue

            if src in ("L2-ARCTIC", "GMU"):
                txt = r["text"].strip()
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                if split == "train":
                    train_texts_by_src[src].append(txt)
                audit[f"kept_{split}_{src}"] += 1
                continue

            if src in EDACC_SOURCES:
                # Faithful spontaneous speech targets: copy punctuation from BaseQwen, strip ONLY pause fillers,
                # NEVER delete real spoken words or replace "one"/"two" with digits!
                q_txt = q_preds.get(uid, "")
                q_lang = q_langs.get(uid, "English")
                if q_lang and q_lang.lower() != "english":
                    audit[f"drop_nonen_{split}_{src}"] += 1
                    continue
                txt = copy_punctuation_from_teacher(r["text"], q_txt) if q_txt else r["text"]
                txt = clean_fillers_train(txt)
                last_w = re.sub(r"[^a-z']", "", txt.split()[-1].lower()) if txt.split() else ""
                if not txt or len(normalize(txt).split()) < 3 or last_w in DANGLING_END:
                    audit[f"drop_frag_{split}_{src}"] += 1
                    continue
                if txt[-1] not in ".?!":
                    if q_txt and q_txt[-1] in ".?!":
                        txt += q_txt[-1]
                    else:
                        txt += "."
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                if split == "train":
                    train_texts_by_src[src].append(txt)
                audit[f"kept_{split}_{src}"] += 1
                continue

            # YouTube sources (VN-IELTS-Student, VN-IELTS-LowBand, VN-TEDx, VN-Tech, Clean-Tech-Anchor)
            w_txt = w_preds.get(uid, "").strip()
            q_txt = q_preds.get(uid, "").strip()
            q_lang = q_langs.get(uid, "English")
            vtt_txt = r["text"].strip()
            if q_lang and q_lang.lower() != "english":
                audit[f"drop_nonen_{split}_{src}"] += 1
                continue
            if not w_txt or len(normalize(w_txt).split()) < 4:
                audit[f"drop_short_{split}_{src}"] += 1
                continue
            if any(ord(c) > 127 and c not in "\u2019\u2018\u201c\u201d\u2013\u2014\u2026" for c in w_txt):
                audit[f"drop_nonascii_{split}_{src}"] += 1
                continue

            wn = normalize_nofill(w_txt)
            qn = normalize_nofill(q_txt)
            vn = normalize_nofill(vtt_txt)
            wq_ratio = SequenceMatcher(None, wn.split(), qn.split(), autojunk=False).ratio() if (wn and qn) else 0.0
            wv_ratio = SequenceMatcher(None, wn.split(), vn.split(), autojunk=False).ratio() if (wn and vn) else 0.0

            # Keep test_coding filtering identical to v5 so test_coding stays 100% comparable!
            if split == "test_coding":
                if not vn or wv_ratio < 0.78:
                    audit[f"drop_disagree_{split}_{src}"] += 1
                    continue
                txt = copy_punctuation_from_teacher(w_txt, q_txt) if q_txt else w_txt
                txt = clean_fillers_train(txt)
                if not is_clean_complete_sentence(txt, strict_start=True):
                    audit[f"drop_incomp_{split}_{src}"] += 1
                    continue
            else:
                # For train & val: accept via EITHER (VTT agreement + basic W-Q sanity) OR high W<->Q dual-teacher consensus!
                # This rescues heavy-accent VN clips where YouTube auto-VTT failed while Whisper & BaseQwen agree >= 84%!
                min_vtt = 0.68 if src == "VN-IELTS-LowBand" else (0.76 if split == "val" else 0.73)
                accepted = (wv_ratio >= min_vtt and (not qn or wq_ratio >= 0.65)) or (wq_ratio >= 0.84)
                if not accepted:
                    audit[f"drop_disagree_{split}_{src}"] += 1
                    continue
                # Prefer BaseQwen punctuation + natural casing/numbers; prefer Whisper words on heavy VN accents
                # and BaseQwen words on Clean-Tech-Anchor when consensus is high.
                base_choice = q_txt if (src == "Clean-Tech-Anchor" and q_txt and wq_ratio >= 0.88) else w_txt
                txt = copy_punctuation_from_teacher(base_choice, q_txt) if q_txt else base_choice
                txt = clean_fillers_train(txt)
                if not is_clean_complete_sentence(txt, strict_start=True):
                    audit[f"drop_incomp_{split}_{src}"] += 1
                    continue

            groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
            if split == "train":
                train_texts_by_src[src].append(txt)
            audit[f"kept_{split}_{src}"] += 1

    # Strict zero-leakage assertions across train / val / all 6 test splits!
    tr_sp = {r[0] for r in groups["train"]}
    va_sp = {r[0] for r in groups["val"]}
    te_sp = {r[0] for k, v in groups.items() if k.startswith("test_") for r in v}
    assert not (tr_sp & va_sp) and not (tr_sp & te_sp) and not (va_sp & te_sp), "Speaker leak!"
    te_txt = {normalize(r[2]) for k, v in groups.items() if k.startswith("test_") for r in v}
    groups["train"] = [r for r in groups["train"] if normalize(r[2]) not in te_txt]

    summary = dict(
        audit=dict(sorted(audit.items())),
        splits={k: dict(n=len(v), speakers=len({r[0] for r in v}),
                        hours=round(sum(len(r[3]) for r in v) / 57600000.0, 4),
                        long_15s_plus=sum(len(r[3]) >= 16000 * 15 for r in v))
                for k, v in sorted(groups.items())},
        train_punct_by_src={src: punct_metrics(txts) for src, txts in sorted(train_texts_by_src.items())},
    )
    (out_dir / "teacher_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 1 V6 TEACHER AUDIT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return groups, summary


# =============================================================================
# STAGE 2: BALANCED V6 EPOCH SAMPLING (VN dominant ~62%, Tech ~24%, Clean Anchor ~16%, L2-ARCTIC capped ~5%)
# =============================================================================
def build_epoch_rows(real_rows, epoch: int, rng: random.Random):
    by_src = collections.defaultdict(list)
    for r in real_rows:
        by_src[r[4]].append(r)
    chosen = []
    for src, items in sorted(by_src.items()):
        items = list(items)
        rng.shuffle(items)
        if src == "L2-ARCTIC":
            # Tight cap (~5%): strong phonetic coverage without 1900s Jack London fiction hijacking the LLM!
            cap = min(len(items), 250)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        elif src == "VN-TEDx":
            cap = min(len(items), 500)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        elif src == "EdAcc":
            chosen.extend(items); chosen.extend(items)  # 2x real Vietnamese spontaneous conversation
        elif src == "VN-Tech":
            # Upweight real accented coding/SWE (up to ~1,000 clips/ep!)
            cap = min(len(items) * 2, 1000)
            pool = items + items
            chosen.extend(pool[:cap])
        elif src == "VN-IELTS-LowBand":
            chosen.extend(items); chosen.extend(items[: int(len(items) * 0.8)])  # 1.8x heavy Band 4.0-5.5
        elif src == "VN-IELTS-Student":
            chosen.extend(items); chosen.extend(items[: len(items) // 2])  # 1.5x examiner-free IELTS
        elif src == "EdAcc-OtherL1":
            cap = min(len(items), 550)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        elif src == "EdAcc-CleanAnchor":
            # Clean conversational English anchor (~10% of epoch)
            cap = min(len(items), 450)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        elif src == "Clean-Tech-Anchor":
            # Clear modern SWE/agentic English anchor (~5-6% of epoch)
            cap = min(len(items), 260)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        else:
            chosen.extend(items)

    rng.shuffle(chosen)
    return chosen


def training_batch(proc, batch, device, dtype, rng: random.Random, np_rng: np.random.Generator, do_aug: bool = True):
    prompts, ends, waves = [], [], []
    for idx_b, r in enumerate(batch):
        ctx_str = make_dynamic_context(r[2], rng) if (do_aug or idx_b == 0) else ""
        auto_lang = (rng.random() < 0.72) if do_aug else (idx_b % 2 == 0)
        messages = [
            {"role": "system", "content": ctx_str},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        prompt = proc.apply_chat_template([messages], add_generation_prompt=True, tokenize=False)[0]
        if auto_lang:
            end = "language English<asr_text>" + r[2] + proc.tokenizer.eos_token
        else:
            prompt += "language English<asr_text>"
            end = r[2] + proc.tokenizer.eos_token
        prompts.append(prompt)
        ends.append(end)
        waves.append(augment_wave(r[3], rng, np_rng) if do_aug else r[3])

    data = proc(text=[p + e for p, e in zip(prompts, ends)], audio=waves, padding=True, return_tensors="pt")
    labels = torch.full_like(data.input_ids, -100)
    for i, end in enumerate(ends):
        ids = proc.tokenizer.encode(end, add_special_tokens=False)
        positions = torch.where(data.attention_mask[i].bool())[0][-len(ids):]
        assert data.input_ids[i, positions].tolist() == ids, f"target boundary mismatch on {batch[i][1]}"
        labels[i, positions] = data.input_ids[i, positions]
    data["labels"] = labels
    if do_aug and "input_features" in data:
        data["input_features"] = apply_spec_augment(
            data["input_features"], data.get("feature_attention_mask"), rng
        )
    out = {}
    for k, v in data.items():
        if torch.is_tensor(v):
            out[k] = v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
        else:
            out[k] = v
    return out


def compute_smoothed_ce_loss(logits: torch.Tensor, labels: torch.Tensor, smoothing: float) -> torch.Tensor:
    """Memory-efficient label-smoothed CE computed only on valid target token positions."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(shift_logits[valid].float(), shift_labels[valid], label_smoothing=smoothing)


def eval_split(asr, rows, name: str, out_dir: Path, language="English", context: str = "",
               check_distractors: bool = False, check_keywords: bool = False, pad_tail_sec: float = 0.0):
    if not rows:
        return {}
    asr.model.eval()
    sorted_rows = sorted(rows, key=lambda r: len(r[3]))
    preds, langs = [], []
    with torch.inference_mode():
        i = 0
        while i < len(sorted_rows):
            dur_i = len(sorted_rows[i][3])
            bs = 1 if dur_i > 16000 * 29 else (4 if dur_i > 16000 * 15 else 8)
            sub = sorted_rows[i:i + bs]
            auds = []
            for r in sub:
                w = r[3]
                if pad_tail_sec > 0.0:
                    w = np.concatenate([w, np.zeros(int(pad_tail_sec * 16000), dtype=np.float32)])
                auds.append((w, 16000))
            res = asr.transcribe(audio=auds, language=language, context=context)
            preds.extend(x.text for x in res)
            langs.extend(x.language or "" for x in res)
            i += bs

    raw = jiwer.process_words([normalize(r[2]) for r in sorted_rows], [normalize(p) for p in preds])
    nf = jiwer.process_words([normalize_nofill(r[2]) for r in sorted_rows], [normalize_nofill(p) for p in preds])
    sym = jiwer.process_words([normalize_sym_clean(r[2]) for r in sorted_rows], [normalize_sym_clean(p) for p in preds])
    pm = punct_metrics(preds)
    lang_en_acc = round(sum(1 for l in langs if l.lower() == "english") / max(1, len(langs)) * 100, 1)

    by_sp = collections.defaultdict(list)
    by_l1 = collections.defaultdict(list)
    for r, p in zip(sorted_rows, preds):
        by_sp[r[0]].append((r[2], p))
        by_l1[r[5]].append((r[2], p))
    per_sp = {
        sp: round(jiwer.process_words([normalize_sym_clean(a) for a, _ in lst], [normalize_sym_clean(b) for _, b in lst]).wer * 100, 2)
        for sp, lst in sorted(by_sp.items())
    }
    per_l1 = {
        l1: round(jiwer.process_words([normalize_sym_clean(a) for a, _ in lst], [normalize_sym_clean(b) for _, b in lst]).wer * 100, 2)
        for l1, lst in sorted(by_l1.items())
    } if len(by_l1) > 1 else {}

    extra = {}
    if check_distractors:
        fp = 0
        for r, p in zip(sorted_rows, preds):
            rl, pl = r[2].lower(), p.lower()
            for probe in CODING_DISTRACTOR_PROBES:
                if probe.lower() in pl and probe.lower() not in rl:
                    fp += 1
        extra["distractor_false_positives"] = fp

    if check_keywords:
        kw_hit, kw_tot = 0, 0
        pair_stats = collections.defaultdict(lambda: [0, 0])
        for r, p in zip(sorted_rows, preds):
            kws = json.loads(r[6]) if r[6] and r[6].startswith("[") else []
            pn = normalize(p)
            for kw in kws:
                kwn = normalize(kw)
                hit = bool(re.search(rf"\b{re.escape(kwn)}\b", pn))
                kw_tot += 1
                kw_hit += int(hit)
                if kwn in ("can't", "build failed", "path", "patch", "pass", "parse", "cache", "catch", "subagent", "subagents", "investigate", "refactor", "root cause"):
                    pair_stats[kwn][0] += int(hit)
                    pair_stats[kwn][1] += 1
        extra["keyword_hits"] = kw_hit
        extra["keyword_total"] = kw_tot
        extra["keyword_acc_pct"] = round(kw_hit / max(1, kw_tot) * 100, 2)
        extra["key_pairs"] = {k: f"{v[0]}/{v[1]}" for k, v in sorted(pair_stats.items())}

    (out_dir / f"{name}.json").write_text(
        json.dumps([dict(id=r[1], speaker=r[0], source=r[4], l1=r[5], reference=r[2], prediction=p, language=l)
                    for r, p, l in zip(sorted_rows, preds, langs)], indent=2),
        encoding="utf-8",
    )
    print(
        f"  [{name}] sym_WER={sym.wer*100:.2f}% raw={raw.wer*100:.2f}% nofill={nf.wer*100:.2f}% "
        f"| commas/100w={pm['commas_100w']} ?/100w={pm['qmarks_100w']} | en={lang_en_acc}% {extra or ''}",
        flush=True,
    )
    return dict(
        wer=round(raw.wer, 5),
        nofill_wer=round(nf.wer, 5),
        sym_clean_wer=round(sym.wer, 5),
        sym_errors=sym.substitutions + sym.deletions + sym.insertions,
        sym_words=sym.hits + sym.substitutions + sym.deletions,
        S=sym.substitutions, D=sym.deletions, I=sym.insertions,
        en_lang_pct=lang_en_acc,
        punct=pm,
        per_speaker=per_sp,
        **(dict(per_l1=per_l1) if per_l1 else {}),
        **extra,
    )


def eval_multi_val(asr, val_buckets: dict, tag: str, vdir: Path, base_val_commas: float) -> dict:
    """Evaluate across val_vn, val_conv, and val_clean_tech in auto mode (matching Echo runtime!)."""
    res = {}
    for bname in ("val_vn", "val_conv", "val_clean_tech"):
        rows = val_buckets.get(bname, [])
        if rows:
            res[bname] = eval_split(asr, rows, f"{tag}_{bname}_auto", vdir, language=None, context="")
    vn_w = res["val_vn"]["sym_clean_wer"] if "val_vn" in res else 0.0
    cv_w = res["val_conv"]["sym_clean_wer"] if "val_conv" in res else vn_w
    ct_w = res["val_clean_tech"]["sym_clean_wer"] if "val_clean_tech" in res else vn_w
    comma_ratio = res["val_vn"]["punct"]["commas_100w"] / max(1.0, base_val_commas) if "val_vn" in res else 1.0
    # Weighted multi-domain objective: prevents trading away spontaneous conv or clear coding speech!
    obj = 0.45 * vn_w + 0.30 * cv_w + 0.25 * ct_w + 0.03 * max(0.0, 0.80 - comma_ratio)
    # Also enforce 100% EN stability penalty if auto-lang ever drifts
    min_en = min((v["en_lang_pct"] for v in res.values()), default=100.0)
    obj += 0.05 * max(0.0, (99.5 - min_en) / 100.0)
    res["comma_ratio"] = round(comma_ratio, 3)
    res["val_obj"] = round(obj, 5)
    print(f"  [{tag}] MULTI-VAL obj={obj:.5f} (vn={vn_w*100:.2f}%, conv={cv_w*100:.2f}%, clean_tech={ct_w*100:.2f}%, comma_ratio={comma_ratio:.2f})", flush=True)
    return res


def scale_adapter_lora_b(adapter_src: Path, adapter_dst: Path, scale: float):
    """Exact WiSE-FT base interpolation: W_base + (scale * B) @ A == (1 - scale)*W_base + scale*W_ft."""
    from safetensors.torch import load_file, save_file
    if adapter_dst.exists():
        shutil.rmtree(adapter_dst)
    shutil.copytree(adapter_src, adapter_dst)
    if abs(scale - 1.0) < 1e-6:
        return
    st_path = adapter_dst / "adapter_model.safetensors"
    tensors = load_file(str(st_path))
    scaled = {}
    for k, v in tensors.items():
        if ".lora_B." in k:
            scaled[k] = (v.float() * scale).to(v.dtype)
        else:
            scaled[k] = v
    save_file(scaled, str(st_path))


def train_variant(variant_name: str, real_rows, val_buckets: dict, model_path: str, out_dir: Path,
                  gpu_id: int, arch_mode: str, base_val_commas: float, is_kaggle: bool,
                  load_barrier: threading.Barrier = None):
    vdir = out_dir / variant_name
    vdir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{gpu_id}" if (is_kaggle or torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    if device == "cpu":
        torch.set_num_threads(6)

    print(f"\n[{variant_name} on {device}] arch_mode={arch_mode}, dtype={dtype}", flush=True)
    with LOAD_LOCK:
        asr = Qwen3ASRModel.from_pretrained(
            str(model_path), dtype=dtype, device_map=device,
            attn_implementation="sdpa", max_new_tokens=220, max_inference_batch_size=8,
        )
    if load_barrier is not None:
        load_barrier.wait()

    if arch_mode == "balanced_r16":
        target_regex = (
            r"(audio_tower\.(layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc[12])|proj[12])"
            r"|model\.layers\.(1[6-9]|2[0-7])\.self_attn\.(q_proj|k_proj|v_proj|o_proj))"
        )
        cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.06, bias="none",
            target_modules=target_regex,
            rank_pattern={r".*model\.layers\..*": 8},
            alpha_pattern={r".*model\.layers\..*": 16},
        )
        audio_lr, llm_lr = 6.0e-5, 1.5e-5
    else:
        # deep_r24_mid_mlp: higher audio rank + mid/upper LLM attn (12..27) + upper LLM MLP (20..27)
        target_regex = (
            r"(audio_tower\.(layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc[12])|proj[12])"
            r"|model\.layers\.(1[2-9]|2[0-7])\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
            r"|model\.layers\.(2[0-7])\.mlp\.(gate_proj|up_proj|down_proj))"
        )
        cfg = LoraConfig(
            r=24, lora_alpha=48, lora_dropout=0.06, bias="none",
            target_modules=target_regex,
            rank_pattern={
                r".*model\.layers\..*\.self_attn\..*": 8,
                r".*model\.layers\..*\.mlp\..*": 4,
            },
            alpha_pattern={
                r".*model\.layers\..*\.self_attn\..*": 16,
                r".*model\.layers\..*\.mlp\..*": 8,
            },
        )
        audio_lr, llm_lr = 5.5e-5, 1.2e-5

    net = get_peft_model(asr.model.thinker, cfg)
    net.print_trainable_parameters()

    llm_backbone = net.base_model.model.model
    llm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    audio_params = [p for n, p in net.named_parameters() if p.requires_grad and "audio_tower" in n]
    llm_params = [p for n, p in net.named_parameters() if p.requires_grad and "audio_tower" not in n]
    param_groups = [
        {"params": audio_params, "lr": audio_lr, "peak_lr": audio_lr},
        {"params": llm_params, "lr": llm_lr, "peak_lr": llm_lr},
    ]
    all_params = audio_params + llm_params
    opt = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    use_fp16 = (device.startswith("cuda") and dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16, init_scale=128)

    # CPU float32 EMA shadow weights (zero extra GPU VRAM!)
    ema_shadow = {n: p.detach().cpu().float().clone() for n, p in net.named_parameters() if p.requires_grad}

    seed_offset = 0 if arch_mode == "balanced_r16" else 47
    rng = random.Random(SEED + seed_offset)
    np_rng = np.random.default_rng(SEED + seed_offset)
    n_epochs = EPOCHS if is_kaggle else 1
    epoch_plans = [
        build_epoch_rows(real_rows, ep, rng) if is_kaggle else list(real_rows)
        for ep in range(1, n_epochs + 1)
    ]
    eff_bs = 16 if is_kaggle else 2
    total_steps = sum(math.ceil(len(plan) / eff_bs) for plan in epoch_plans)
    warmup_steps = max(1, int(total_steps * 0.06))
    print(f"[{variant_name}] {n_epochs} epochs, clips/ep={[len(p) for p in epoch_plans]}, {total_steps} steps, lr=({audio_lr},{llm_lr})", flush=True)

    start = time.monotonic()
    global_step, skipped = 0, 0
    log, candidates = [], {}
    best_val_obj, best_tag = 1e9, ""

    for ep_idx, ep_rows in enumerate(epoch_plans, 1):
        print(f"\n[{variant_name}] === EPOCH {ep_idx}/{n_epochs} ===", flush=True)
        llm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        net.train()
        for i_g in range(0, len(ep_rows), eff_bs):
            group = sorted(ep_rows[i_g:i_g + eff_bs], key=lambda x: len(x[3]))
            global_step += 1
            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            bad_mb = False
            did_scale = False
            j = 0
            while j < len(group):
                mb_sz = 2 if (not is_kaggle or len(group[min(len(group) - 1, j + 3)][3]) > 16000 * 15) else 4
                mb = group[j:j + mb_sz]
                j += mb_sz
                x = training_batch(asr.processor, mb, device, dtype, rng, np_rng, do_aug=is_kaggle)
                labels = x.pop("labels")
                with torch.autocast("cuda", dtype=dtype, enabled=device.startswith("cuda")):
                    outputs = net(**x, use_cache=False)
                    raw_loss = compute_smoothed_ce_loss(outputs.logits, labels, LABEL_SMOOTHING)
                    loss = raw_loss * (len(mb) / len(group))
                if not torch.isfinite(loss):
                    bad_mb = True
                    break
                scaler.scale(loss).backward()
                did_scale = True
                total_loss += loss.item()
            if bad_mb:
                skipped += 1
                opt.zero_grad(set_to_none=True)
                if use_fp16 and did_scale:
                    scaler.update()
                continue
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            if global_step <= warmup_steps:
                mult = global_step / warmup_steps
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["peak_lr"] * mult
            scaler.step(opt)
            scaler.update()

            # Update CPU EMA shadow weights (adaptive early ramp so step 1-50 don't cling to zero init)
            eff_decay = min(EMA_DECAY, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for n, p in net.named_parameters():
                    if p.requires_grad:
                        ema_shadow[n].mul_(eff_decay).add_(p.detach().cpu().float(), alpha=1.0 - eff_decay)

            log.append(dict(step=global_step, epoch=ep_idx, loss=round(total_loss, 4), lr=opt.param_groups[0]["lr"],
                            grad=float(norm) if torch.isfinite(norm) else None))
            if global_step == 1 or global_step % 40 == 0 or global_step == total_steps:
                print(f"  [{variant_name}] step {global_step}/{total_steps} ep={ep_idx} loss={total_loss:.4f} grad={norm:.2f} elapsed={time.monotonic()-start:.0f}s", flush=True)

        assert all(torch.isfinite(p).all() for p in all_params), f"Non-finite weights in {variant_name}"
        ep_dir = vdir / f"adapter_ep{ep_idx}"
        net.save_pretrained(ep_dir, save_embedding_layers=False)
        (vdir / "training.json").write_text(json.dumps(log), encoding="utf-8")

        llm_backbone.gradient_checkpointing_disable()
        net.eval()
        asr.model.thinker = net.get_base_model()
        tag = f"ep{ep_idx}"
        print(f"[{variant_name}] --- MULTI-DOMAIN VAL EVAL {tag} ---", flush=True)
        v_res = eval_multi_val(asr, val_buckets, tag, vdir, base_val_commas)
        candidates[tag] = v_res
        if v_res["val_obj"] < best_val_obj or not best_tag:
            best_val_obj = v_res["val_obj"]
            best_tag = tag

    # Save & evaluate final EMA weights!
    saved_live = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n, p in net.named_parameters():
            if p.requires_grad:
                p.copy_(ema_shadow[n].to(device=p.device, dtype=p.dtype))
    ema_dir = vdir / "adapter_ema"
    net.save_pretrained(ema_dir, save_embedding_layers=False)
    llm_backbone.gradient_checkpointing_disable()
    net.eval()
    asr.model.thinker = net.get_base_model()
    print(f"[{variant_name}] --- MULTI-DOMAIN VAL EVAL ema ---", flush=True)
    ema_res = eval_multi_val(asr, val_buckets, "ema", vdir, base_val_commas)
    candidates["ema"] = ema_res
    if ema_res["val_obj"] < best_val_obj:
        best_val_obj = ema_res["val_obj"]
        best_tag = "ema"

    # Stage 2.5: Exact WiSE-FT base-interpolation sweep on the best candidate!
    best_src = vdir / f"adapter_{best_tag}"
    best_wise_scale = 1.0
    if is_kaggle:
        print(f"\n[{variant_name}] --- STAGE 2.5: WiSE-FT SWEEP ON {best_tag} ---", flush=True)
        for wise_s in (0.80, 0.90):
            tmp_dir = vdir / f"adapter_{best_tag}_s{int(wise_s*100)}"
            scale_adapter_lora_b(best_src, tmp_dir, wise_s)
            # Load scaled LoRA weights directly into live `net` for fast eval without reloading base model!
            from safetensors.torch import load_file
            scaled_sd = load_file(str(tmp_dir / "adapter_model.safetensors"))
            matched = 0
            with torch.no_grad():
                for n, p in net.named_parameters():
                    if not p.requires_grad:
                        continue
                    sk = n.replace(".default.", ".")
                    if sk in scaled_sd:
                        p.copy_(scaled_sd[sk].to(device=p.device, dtype=p.dtype))
                        matched += 1
                    elif n in scaled_sd:
                        p.copy_(scaled_sd[n].to(device=p.device, dtype=p.dtype))
                        matched += 1
            assert matched == len(all_params), f"WiSE-FT load mismatch: {matched} vs {len(all_params)}"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            wtag = f"{best_tag}_wise{int(wise_s*100)}"
            w_res = eval_multi_val(asr, val_buckets, wtag, vdir, base_val_commas)
            candidates[wtag] = w_res
            if w_res["val_obj"] < best_val_obj:
                best_val_obj = w_res["val_obj"]
                best_wise_scale = wise_s

    # Finalize winning adapter directory for this variant
    final_dir = vdir / "adapter"
    scale_adapter_lora_b(best_src, final_dir, best_wise_scale)
    cfg_p = final_dir / "adapter_config.json"
    acfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    acfg["base_model_name_or_path"] = BASE
    acfg["task_type"] = "CAUSAL_LM"
    cfg_p.write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")

    res = dict(
        variant=variant_name,
        arch_mode=arch_mode,
        best_checkpoint=best_tag,
        best_wise_scale=best_wise_scale,
        best_val_obj=round(best_val_obj, 5),
        steps=global_step,
        skipped_steps=skipped,
        trainable_parameters=sum(p.numel() for p in all_params),
        seconds=round(time.monotonic() - start, 1),
        candidates=candidates,
    )
    (vdir / "val_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{variant_name}] FINISHED in {res['seconds']}s | best={best_tag} (wise={best_wise_scale}) | val_obj={best_val_obj:.5f}", flush=True)
    del net, opt, scaler, asr
    if is_kaggle:
        torch.cuda.empty_cache()
    return res


def run_full_test_suite(asr, groups, label: str, out_dir: Path):
    suite = {}
    for split_name in ("test_read_tlv", "test_read_multi", "test_conv", "test_coding", "test_spoken_prompts", "test_other_accents"):
        rows = groups.get(split_name, [])
        if not rows:
            continue
        is_sp = (split_name == "test_spoken_prompts")
        suite[split_name] = {}
        suite[split_name]["forced_en"] = eval_split(
            asr, rows, f"{label}_{split_name}_forced", out_dir,
            language="English", context="", check_keywords=is_sp,
        )
        suite[split_name]["auto_no_hint"] = eval_split(
            asr, rows, f"{label}_{split_name}_auto", out_dir,
            language=None, context="", check_keywords=is_sp,
        )
        if split_name in ("test_coding", "test_conv", "test_spoken_prompts"):
            suite[split_name]["auto_with_hints"] = eval_split(
                asr, rows, f"{label}_{split_name}_hints", out_dir,
                language=None, context=CODING_EVAL_HINTS,
                check_distractors=(split_name != "test_spoken_prompts"),
                check_keywords=is_sp,
            )
        if split_name == "test_conv":
            suite[split_name]["auto_padded_tail_05s"] = eval_split(
                asr, rows, f"{label}_{split_name}_pad05", out_dir,
                language=None, context="", pad_tail_sec=0.5,
            )
    return suite


def split_val_buckets(val_rows) -> dict:
    buckets = dict(val_vn=[], val_conv=[], val_clean_tech=[])
    for r in val_rows:
        src = r[4]
        if src == "Clean-Tech-Anchor":
            buckets["val_clean_tech"].append(r)
        elif src in ("EdAcc", "EdAcc-OtherL1", "EdAcc-CleanAnchor"):
            buckets["val_conv"].append(r)
        else:
            buckets["val_vn"].append(r)
    return buckets


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args, _ = parser.parse_known_args()
    if args.out is not None:
        OUT = args.out
        OUT.mkdir(exist_ok=True, parents=True)

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if KAGGLE and args.data is None:
        assert torch.cuda.is_available()
        src = Path("/kaggle/input")
        raw_parquet = next(src.rglob("vi_english17_v6_raw.parquet"))
        model_path = str(next(p.parent for p in src.rglob("revision.txt") if p.read_text().strip() == REV))
        device, dtype, is_kaggle = "cuda:0", torch.float16, True
        print("KAGGLE V6 on", torch.cuda.get_device_name(0), "x", torch.cuda.device_count(), flush=True)
        for fn in ("teacher_whisper.json", "teacher_base_qwen.json"):
            hit = next(src.rglob(fn), None)
            if hit is not None and not (OUT / fn).exists():
                shutil.copyfile(hit, OUT / fn)
                print(f"[CACHE] Seeded {fn} from {hit}", flush=True)
    else:
        raw_parquet = args.data or Path("data17_v6/vi_english17_v6_raw.parquet")
        model_path = args.model or "model17"
        device, dtype, is_kaggle = "cpu", torch.float32, False
        torch.set_num_threads(6)
        print("LOCAL CPU SMOKE TEST V6", flush=True)

    if (raw_parquet.parent / "CREDITS.txt").exists():
        shutil.copyfile(raw_parquet.parent / "CREDITS.txt", OUT / "CREDITS.txt")

    groups, teacher_summary = run_teacher_fusion(raw_parquet, model_path, OUT, is_kaggle)
    if not is_kaggle:
        # Keep representative slices from each split for fast CPU smoke test
        groups = {k: v[:2] for k, v in groups.items() if v}

    val_buckets = split_val_buckets(groups["val"])
    print("Multi-domain val buckets:", {k: len(v) for k, v in val_buckets.items()}, flush=True)

    print("\n=== BASELINE MULTI-VAL + 6 UNTOUCHED TEST SPLITS ===", flush=True)
    asr_base = Qwen3ASRModel.from_pretrained(
        model_path, dtype=dtype, device_map=device,
        attn_implementation="sdpa", max_new_tokens=220, max_inference_batch_size=8,
    )
    base_val = eval_multi_val(asr_base, val_buckets, "base", OUT, base_val_commas=7.52)
    base_val_commas = base_val["val_vn"]["punct"]["commas_100w"] if "val_vn" in base_val else 7.52
    base_test = run_full_test_suite(asr_base, groups, "base", OUT)
    del asr_base
    if is_kaggle:
        torch.cuda.empty_cache()

    print("\n=== STAGE 2: PARALLEL V6 ABLATION (balanced_r16_ema vs deep_r24_mid_mlp_ema) ===", flush=True)
    if is_kaggle and torch.cuda.device_count() >= 2:
        errs = []
        results_box = {}
        barrier = threading.Barrier(2)
        def run_var(vname, gid, mode):
            try:
                torch.cuda.set_device(gid)
                results_box[vname] = train_variant(
                    vname, groups["train"], val_buckets, model_path, OUT, gid, mode,
                    base_val_commas, True, load_barrier=barrier,
                )
            except Exception as ex:
                errs.append((vname, ex)); raise
        t0 = threading.Thread(target=run_var, args=("v6_balanced_r16", 0, "balanced_r16"))
        t1 = threading.Thread(target=run_var, args=("v6_deep_r24_mlp", 1, "deep_r24_mid_mlp"))
        t0.start(); t1.start()
        t0.join(); t1.join()
        if errs:
            raise RuntimeError(f"Variant training failed: {errs}")
        res_a, res_b = results_box["v6_balanced_r16"], results_box["v6_deep_r24_mlp"]
    else:
        res_a = train_variant("v6_balanced_r16", groups["train"], val_buckets, model_path, OUT, 0, "balanced_r16", base_val_commas, is_kaggle)
        res_b = train_variant("v6_deep_r24_mlp", groups["train"], val_buckets, model_path, OUT, 0, "deep_r24_mid_mlp", base_val_commas, is_kaggle)

    winner = res_b if res_b["best_val_obj"] < res_a["best_val_obj"] else res_a
    win_name = winner["variant"]
    print(f"\n=== MULTI-VAL WINNER: {win_name} (r16={res_a['best_val_obj']} vs deep_r24_mlp={res_b['best_val_obj']}) ===", flush=True)

    best_dst = OUT / "adapter"
    if best_dst.exists():
        shutil.rmtree(best_dst)
    shutil.copytree(OUT / win_name / "adapter", best_dst)

    print("\n=== STAGE 3: FINAL UNTOUCHED TEST SUITE (BOTH V6 VARIANTS x 6 SPLITS) ===", flush=True)
    test_results = {}
    for vname in (win_name, "v6_deep_r24_mlp" if win_name == "v6_balanced_r16" else "v6_balanced_r16"):
        asr_t = Qwen3ASRModel.from_pretrained(
            model_path, dtype=dtype, device_map=device,
            attn_implementation="sdpa", max_new_tokens=220, max_inference_batch_size=8,
        )
        wrapper = PeftModel.from_pretrained(asr_t.model.thinker, str(OUT / vname / "adapter"))
        asr_t.model.thinker = wrapper.get_base_model()
        asr_t.model.eval()
        test_results[vname] = run_full_test_suite(asr_t, groups, vname, OUT)
        del wrapper, asr_t
        if is_kaggle:
            torch.cuda.empty_cache()

    metrics = dict(
        version="v6_real_anchor_tech_wiseft",
        base=BASE,
        revision=REV,
        seed=SEED,
        teacher_summary=teacher_summary,
        base_val=base_val,
        base_test=base_test,
        ablation=dict(v6_balanced_r16=res_a, v6_deep_r24_mlp=res_b),
        val_selected_winner=win_name,
        winner_test=test_results[win_name],
        all_variant_tests=test_results,
    )
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nFINISHED V6! Winner:", win_name, flush=True)


if __name__ == "__main__":
    main()
