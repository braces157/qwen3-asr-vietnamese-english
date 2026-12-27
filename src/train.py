"""V5 End-to-End Pipeline for Qwen3-ASR-1.7B Vietnamese & Non-Native English (Kaggle T4 x2).

Implements ALL 10 peer-review improvements on top of v4:
1. Audited overrides for all 503 suspicious YouTube clips (#1) + duplicate video removal
2. Clean test_coding (VNTECH-PolyglotSWE dropped) + human_verified_refs support (#2)
3. Strict half-sentence / dangling-clause guard (#3)
4. Parallel T4 x2 ablation: v5_real_only (cuda:0) vs v5_real_plus_10pct_tts (cuda:1) using VieNeu-TTS v3 Turbo
   clones of train-only EdAcc voices + central/north/south presets, with 100% room/fan/keyboard noise on TTS
   and strict real-speech val gating (keep TTS ONLY if real speech improves!) + 72-clip spoken-prompts test (#4)
5. Sound-alike minimal-pair disambiguation (can/can't, build/bill, parse/pass/path/patch, cache/catch/cash, test/task)
   with audio_plus_llm (r=16 audio + r=8 LLM layers 16..27) (#5)
6. 10 new Band 4.0-5.5 Vietnamese IELTS speakers (upweighted 1.8x, TEDx capped) + failed clips saved for listening (#6)
7. Consistent symmetric normalization (raw_wer, nofill_wer, sym_clean_wer) (#7)
8. Random 0.0-1.0s silence padding before & after training clips + tail-word silence stress check (#8)
9. EdAcc non-Vietnamese non-native accents (~1.9h train, Vietnamese stays dominant ~75%+) + separate test_other_accents
   with per-L1 accent breakdown (#9)
10. Clean disjoint comparison splits + zero test leakage (#10)
"""
import os, sys, subprocess, io, json, re, random, time, math, shutil, collections, logging, argparse, threading
from pathlib import Path
from difflib import SequenceMatcher

KAGGLE = Path("/kaggle/working").is_dir()
if KAGGLE and os.environ.get("V5_DEPS_INSTALLED") != "1":
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "qwen-asr==0.0.6"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "transformers==4.57.6", "peft==0.18.1", "accelerate==1.12.0",
        "nagisa==0.2.11", "librosa>=0.10", "jiwer==4.0.0", "soundfile", "soxr"])
    os.environ["V5_DEPS_INSTALLED"] = "1"

os.environ.update(
    HF_HUB_DISABLE_XET="1",
    TOKENIZERS_PARALLELISM="false",
    USE_TF="0",
    USE_FLAX="0",
    HF_HUB_DOWNLOAD_TIMEOUT="180",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)

import torch
import numpy as np
import soundfile as sf
import soxr
import jiwer
import pyarrow.parquet as pq
from qwen_asr import Qwen3ASRModel
from peft import LoraConfig, get_peft_model, PeftModel

logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)

BASE = "Qwen/Qwen3-ASR-1.7B"
REV = "7278e1e70fe206f11671096ffdd38061171dd6e5"
WHISPER_ID = "openai/whisper-large-v3-turbo"
SEED = 2026
EPOCHS = 3
AUDIO_LR = 8.5e-5
LLM_LR = 2.5e-5
WEIGHT_DECAY = 0.01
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
    "subagent", "subagents", "spin up", "spin up a subagent", "spin some subagents",
    "delegate", "orchestrator", "worktree", "handoff", "context window",
    "prompt", "system prompt", "tool call", "MCP", "MCP server", "skill",
    "slash command", "background task", "parallel", "compact", "compaction",
    "sandbox", "headless", "daemon", "checklist", "artifact", "plan",
    "investigate", "investigate the cause", "root cause", "reproduce", "reproduce the bug",
    "fix the bug", "check the logs", "stack trace", "breakpoint", "edge case",
    "race condition", "memory leak", "bottleneck", "flake", "flaky test",
    "regression", "regression test", "smoke test", "dry run", "run the tests",
    "fallback", "rollback", "hotfix", "workaround", "timeout", "error handling",
    "unit test", "integration test", "end-to-end", "mocking", "fixture", "verify",
    "add a feature", "implement", "scaffold", "refactor", "wire up", "hook up",
    "clean up", "migrate", "deprecate", "optimize", "benchmark", "profile",
    "double check", "step by step", "break it down", "make a plan",
    "review the diff", "code review", "open a PR", "pull request", "merge conflict",
    "branch", "checkout", "commit", "rebase", "cherry-pick", "squash", "stash",
    "parse", "pass", "path", "patch", "cache", "catch", "build", "task", "test",
    "monorepo", "workspace", "entrypoint", "config", "env var", "dotenv",
    "frontend", "backend", "fullstack", "middleware", "webhook", "endpoint",
    "microservice", "schema", "migration", "payload", "header", "status code",
    "API key", "token", "rate limit", "pagination", "indexing", "foreign key",
    "transaction", "sharding", "replica", "latency", "throughput",
    "CI/CD", "pipeline", "deploy", "production", "staging", "localhost", "proxy",
    "TypeScript", "JavaScript", "Python", "React", "Next.js", "Angular", "Node.js",
    "PostgreSQL", "MongoDB", "Redis", "GraphQL", "Docker", "Kubernetes", "Terraform",
    "async", "await", "OAuth", "JWT", "CORS", "GitHub", "Prisma", "Supabase",
    "FastAPI", "PyTorch", "TensorFlow", "ONNX", "LoRA", "WebSocket", "gRPC",
    "REST API", "JSON", "YAML", "SQL", "linter", "bundler", "webpack", "Vite",
    "Tailwind", "Zustand", "Redux", "RxJS", "ngTemplateOutlet", "dependency injection",
    "container", "serverless", "Lambda", "S3", "Cloudflare", "Nginx", "regex",
    "serializer", "deadlock", "mutex", "coroutine", "thread", "embedding",
    "tokenizer", "transformer", "checkpoint", "inference", "quantization",
    "npm", "pnpm", "pip", "uv", "Cargo", "Rust", "Golang", "C++", "Linux", "CLI",
]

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

OUT = Path("/kaggle/working" if KAGGLE else "run17_v5/smoke")
OUT.mkdir(exist_ok=True, parents=True)
LOAD_LOCK = threading.Lock()


def normalize(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'")).split())


def normalize_nofill(s: str) -> str:
    return " ".join(w for w in normalize(s).split() if w not in FILLERS)


def normalize_numbers_to_digits(text: str) -> str:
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


def clean_stumbles(text: str) -> str:
    text = text.replace("*", "")
    words = [w for w in text.split() if re.sub(r"[^a-z']", "", w.lower().replace("’", "'")) not in FILLERS]
    d1 = []
    for w in words:
        nw = re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'"))
        pnw = re.sub(r"[^a-z0-9']", "", d1[-1].lower().replace("’", "'")) if d1 else ""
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


def normalize_sym_clean(s: str) -> str:
    """Symmetric clean normalization (#7/#10): applies identical digits + stumble cleanup to BOTH ref and pred."""
    return normalize_nofill(normalize_numbers_to_digits(clean_stumbles(s)))


def copy_punctuation_from_teacher(target_text: str, teacher_text: str) -> str:
    if not target_text.strip() or not teacher_text.strip():
        return target_text
    t_toks = target_text.split()
    q_toks = teacher_text.split()
    t_norm = [re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'")) for w in t_toks]
    q_norm = [re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'")) for w in q_toks]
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
    """Enforce #3 (zero half sentences / Whisper-punctuated cut clauses) & #10 (no forced mid-sentence caps)."""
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
# ACOUSTIC AUGMENTATIONS (#4 100% noisy TTS + #6 room/fan/kb + #7 peak-safe + #8 0-1s edge silence!)
# =============================================================================
def add_synthetic_reverb(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    rt60 = rng.uniform(0.15, 0.45)
    ir_len = int(rt60 * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    decay = np.exp(-6.9077 * t / rt60)
    ir = np_rng.normal(0.0, 1.0, size=ir_len).astype(np.float32) * decay * 0.12
    ir[0] = 1.0
    for _ in range(5):
        tap = int(rng.uniform(0.010, 0.075) * sr)
        if tap < ir_len:
            ir[tap] += rng.uniform(0.15, 0.40) * rng.choice([-1.0, 1.0])
    ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-6)
    wet = rng.uniform(0.14, 0.35)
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
    snr_db = rng.uniform(13.0, 26.0)
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (y + noise * (target_n_rms / noise_rms)).astype(np.float32)


def add_keyboard_clicks(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    out = y.copy()
    sig_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-6
    for _ in range(rng.randint(2, 7)):
        clen = int(rng.uniform(0.008, 0.022) * sr)
        if len(out) <= clen + 100:
            continue
        pos = rng.randint(0, len(out) - clen - 1)
        env = np.exp(-np.linspace(0.0, 7.0, clen, dtype=np.float32))
        click = np_rng.normal(0.0, 1.0, size=clen).astype(np.float32) * env
        click[1:] = click[1:] - 0.7 * click[:-1]
        click = click / (np.max(np.abs(click)) + 1e-6) * sig_rms * rng.uniform(0.25, 0.9)
        out[pos:pos + clen] += click
    return out


def pad_edge_silence(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """Add random 0.0-1.0s silence before & after training clips (#8: prevents losing the last word!)."""
    max_add = max(0, sr * 29 - len(y))
    if max_add < int(0.1 * sr):
        return y
    pre_s = rng.uniform(0.0, min(1.0, max_add / (2 * sr)))
    post_s = rng.uniform(0.0, min(1.0, (max_add / sr) - pre_s))
    n_pre = int(pre_s * sr)
    n_post = int(post_s * sr)
    if n_pre == 0 and n_post == 0:
        return y
    # Mix true digital silence (50%) and ultra-faint room floor (50%)
    if rng.random() < 0.5:
        pre = np.zeros(n_pre, dtype=np.float32)
        post = np.zeros(n_post, dtype=np.float32)
    else:
        pre = np_rng.normal(0.0, 1.5e-4, size=n_pre).astype(np.float32)
        post = np_rng.normal(0.0, 1.5e-4, size=n_post).astype(np.float32)
    return np.concatenate([pre, y, post]).astype(np.float32, copy=False)


def augment_wave(y: np.ndarray, rng: random.Random, np_rng: np.random.Generator, is_tts: bool = False) -> np.ndarray:
    """Speed + random 0-1s edge silence (#8) + room reverb/fan/keyboard (#6; MANDATORY on 100% of TTS #4!) + peak-safe gain (#7)."""
    speed = rng.choice([0.92, 1.0, 1.0, 1.08])
    if speed != 1.0:
        y2 = soxr.resample(y, 16000, int(round(16000 / speed)))
        if 8000 <= len(y2) <= 16000 * 28:
            y = y2.astype(np.float32, copy=False)

    # #8: Random 0.0-1.0s silence before and after clip (75% of real clips, 100% of TTS clips)
    if is_tts or rng.random() < 0.75:
        y = pad_edge_silence(y, rng, np_rng)

    if is_tts:
        # #4: EVERY synthetic TTS clip MUST receive room reverb + fan/AC noise (plus optional keyboard clicks)
        # because raw TTS audio sounds too clean!
        y = add_synthetic_reverb(y, rng, np_rng)
        y = add_fan_ac_noise(y, rng, np_rng)
        if rng.random() < 0.45:
            y = add_keyboard_clicks(y, rng, np_rng)
    else:
        if rng.random() < 0.35:
            y = add_synthetic_reverb(y, rng, np_rng)
        if rng.random() < 0.40:
            y = add_fan_ac_noise(y, rng, np_rng)
        if rng.random() < 0.25:
            y = add_keyboard_clicks(y, rng, np_rng)

    peak = float(np.max(np.abs(y))) + 1e-6
    gain_db = rng.uniform(-10.0, 4.0)
    safe_scale = min(10.0 ** (gain_db / 20.0), 0.95 / peak)
    return (y * safe_scale).astype(np.float32, copy=False)


def apply_spec_augment(feats, feat_mask, rng):
    feats = feats.clone()
    B, F, T = feats.shape
    for b in range(B):
        valid_t = int(feat_mask[b].sum().item()) if feat_mask is not None else T
        if valid_t < 20:
            continue
        fill = feats[b, :, :valid_t].mean()
        for _ in range(2):
            f_w = rng.randint(0, min(14, F // 4))
            if f_w > 0:
                f0 = rng.randint(0, F - f_w)
                feats[b, f0:f0 + f_w, :valid_t] = fill
        max_tw = max(1, min(35, int(valid_t * 0.06)))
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
    distractors = [d for d in CODING_DISTRACTORS if d.lower() not in norm_t]
    rng.shuffle(distractors)
    chosen.extend(distractors[: rng.randint(6, 14)])
    rng.shuffle(chosen)
    return ", ".join(chosen)


# =============================================================================
# STAGE 1: INCREMENTAL DUAL-TEACHER PASS (reuses v4 cache -> only transcribes NEW v5 clips!)
# =============================================================================
def teacher_worker_whisper(parquet_path_str, out_json_str, gpu_id, cached_preds: dict):
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    preds = dict(cached_preds)
    items = []
    for batch in pq.ParquetFile(parquet_path_str).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r["source"] in ("VN-IELTS-Student", "VN-IELTS-LowBand", "VN-TEDx", "VN-Tech") and r["vtt_kind"] not in ("audited_override", "human_verified"):
                if r["id"] not in preds:
                    y, sr = sf.read(io.BytesIO(r["audio"]), dtype="float32")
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
            WHISPER_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True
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


def teacher_worker_base_qwen(parquet_path_str, model_path_str, out_json_str, gpu_id, cached_preds: dict):
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    preds = dict(cached_preds)
    items = []
    for batch in pq.ParquetFile(parquet_path_str).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r["split"] in ("test_read_tlv", "test_conv", "test_spoken_prompts", "test_other_accents"):
                continue
            if r["source"] in ("L2-ARCTIC", "GMU", "VieNeu-TTS-Coding") or r["vtt_kind"] in ("audited_override", "human_verified"):
                continue
            if r["id"] not in preds:
                y, sr = sf.read(io.BytesIO(r["audio"]), dtype="float32")
                items.append((r["id"], y))
    if not items:
        Path(out_json_str).write_text(json.dumps(preds), encoding="utf-8")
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
            res = asr.transcribe(audio=[(x[1], 16000) for x in sub], language="English")
            for (uid, _), r in zip(sub, res):
                preds[uid] = r.text.strip()
            i += bs
            step_i += 1
            if step_i % 40 == 0:
                print(f"  [BaseQwen] {i}/{len(items)} ({time.monotonic()-t0:.0f}s)", flush=True)
    Path(out_json_str).write_text(json.dumps(preds), encoding="utf-8")
    print(f"[Teacher-BaseQwen] DONE +{len(items)} new ({len(preds)} total) in {time.monotonic()-t0:.1f}s", flush=True)


def run_teacher_fusion(raw_parquet: Path, model_path: str, out_dir: Path, is_kaggle: bool):
    w_json = out_dir / "teacher_whisper.json"
    q_json = out_dir / "teacher_base_qwen.json"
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
            t2 = threading.Thread(target=run_safe, args=(teacher_worker_base_qwen, str(raw_parquet), str(model_path), str(q_json), 1, q_cached))
            t1.start(); t2.start()
            t1.join(); t2.join()
            if errs:
                raise RuntimeError(f"Teacher pass failed: {errs}")
        else:
            teacher_worker_whisper(str(raw_parquet), str(w_json), 0, w_cached)
            torch.cuda.empty_cache()
            teacher_worker_base_qwen(str(raw_parquet), str(model_path), str(q_json), 0, q_cached)
            torch.cuda.empty_cache()

    w_preds = json.loads(w_json.read_text(encoding="utf-8")) if w_json.exists() else {}
    q_preds = json.loads(q_json.read_text(encoding="utf-8")) if q_json.exists() else {}

    # Row tuple: (speaker, id, text, wave, source, l1_group, extra_meta)
    groups = collections.defaultdict(list)
    audit = collections.Counter()
    failed_lowband_pile = []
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

            # Untouched benchmark test splits (exact references!)
            if split in ("test_read_tlv", "test_conv", "test_spoken_prompts", "test_other_accents"):
                groups[split].append((r["speaker"], uid, r["text"], y, src, l1g, meta))
                continue

            # Synthetic VieNeu-TTS coding/minimal-pair prompts (exact ground-truth text!)
            if split == "train_tts":
                txt = normalize_numbers_to_digits(r["text"].strip())
                groups["train_tts"].append((r["speaker"], uid, txt, y, src, l1g, meta))
                train_texts_by_src[src].append(txt)
                audit["kept_train_tts"] += 1
                continue

            if not is_kaggle:
                txt = r["text"].strip()
                if txt and txt[-1] not in ".?!":
                    txt += "."
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                continue

            # Human-audited overrides (#1) & human-verified eval refs (#2) — TRUST DIRECTLY!
            if r["vtt_kind"] in ("audited_override", "human_verified"):
                txt = normalize_numbers_to_digits(clean_stumbles(r["text"].strip()))
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                if split == "train":
                    train_texts_by_src[src].append(txt)
                audit[f"kept_audited_{split}_{src}"] += 1
                continue

            if src in ("L2-ARCTIC", "GMU"):
                txt = normalize_numbers_to_digits(r["text"].strip())
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                if split == "train":
                    train_texts_by_src[src].append(txt)
                audit[f"kept_{split}_{src}"] += 1
                continue

            if src in ("EdAcc", "EdAcc-OtherL1", "Suitcase", "Silencio"):
                q_txt = q_preds.get(uid, "")
                txt = copy_punctuation_from_teacher(r["text"], q_txt) if q_txt else r["text"]
                txt = normalize_numbers_to_digits(clean_stumbles(txt))
                if txt and txt[0].islower():
                    txt = txt[0].upper() + txt[1:]
                last_w = re.sub(r"[^a-z']", "", txt.split()[-1].lower()) if txt.split() else ""
                if not txt or len(normalize(txt).split()) < 2 or last_w in DANGLING_END:
                    audit[f"drop_frag_{split}_{src}"] += 1
                    continue
                if txt[-1] not in ".?!":
                    if q_txt and q_txt[-1] in ".?!":
                        txt += q_txt[-1]
                    else:
                        audit[f"drop_noterm_{split}_{src}"] += 1
                        continue
                groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
                if split == "train":
                    train_texts_by_src[src].append(txt)
                audit[f"kept_{split}_{src}"] += 1
                continue

            # YouTube splits (VN-IELTS-Student, VN-IELTS-LowBand, VN-TEDx, VN-Tech)
            w_txt = w_preds.get(uid, "").strip()
            q_txt = q_preds.get(uid, "").strip()
            vtt_txt = r["text"].strip()
            if not w_txt or len(normalize(w_txt).split()) < 4:
                audit[f"drop_short_{split}_{src}"] += 1
                continue
            if any(ord(c) > 127 and c not in "’‘“”–—…" for c in w_txt):
                audit[f"drop_nonascii_{split}_{src}"] += 1
                continue

            wn = normalize_nofill(w_txt)
            vn = normalize_nofill(vtt_txt)
            if not wn or not vn:
                audit[f"drop_empty_{split}_{src}"] += 1
                continue
            ratio = SequenceMatcher(None, wn.split(), vn.split(), autojunk=False).ratio()
            # Gentler threshold (0.68) for heavy Band 4.0-5.5 Vietnamese accents (#6), save failed ones for listening!
            if src == "VN-IELTS-LowBand":
                min_ratio = 0.68
            else:
                min_ratio = 0.78 if split != "train" else (0.72 if r["vtt_kind"] == "manual" else 0.74)

            if ratio < min_ratio:
                audit[f"drop_disagree_{split}_{src}"] += 1
                if src in ("VN-IELTS-LowBand", "VN-IELTS-Student"):
                    failed_lowband_pile.append(dict(id=uid, speaker=r["speaker"], source=src, ratio=round(ratio, 3), whisper=w_txt, base_qwen=q_txt, vtt=vtt_txt))
                continue

            txt = copy_punctuation_from_teacher(w_txt, q_txt) if q_txt else w_txt
            txt = normalize_numbers_to_digits(clean_stumbles(txt))
            if not is_clean_complete_sentence(txt, strict_start=True):
                audit[f"drop_incomp_{split}_{src}"] += 1
                if src == "VN-IELTS-LowBand":
                    failed_lowband_pile.append(dict(id=uid, speaker=r["speaker"], source=src, reason="incomp", whisper=w_txt, base_qwen=q_txt, vtt=vtt_txt))
                continue

            groups[split].append((r["speaker"], uid, txt, y, src, l1g, meta))
            if split == "train":
                train_texts_by_src[src].append(txt)
            audit[f"kept_{split}_{src}"] += 1

    # Strict zero-leakage assertions across train / val / test!
    tr_sp = {r[0] for k in ("train", "train_tts") for r in groups[k]}
    va_sp = {r[0] for r in groups["val"]}
    te_sp = {r[0] for k, v in groups.items() if k.startswith("test_") for r in v}
    assert not (tr_sp & va_sp) and not (tr_sp & te_sp) and not (va_sp & te_sp), "Speaker leak!"
    te_txt = {normalize(r[2]) for k, v in groups.items() if k.startswith("test_") for r in v}
    groups["train"] = [r for r in groups["train"] if normalize(r[2]) not in te_txt]
    groups["train_tts"] = [r for r in groups["train_tts"] if normalize(r[2]) not in te_txt]

    if failed_lowband_pile:
        (out_dir / "lowband_failed_review_pile.json").write_text(json.dumps(failed_lowband_pile, indent=2), encoding="utf-8")

    summary = dict(
        audit=dict(sorted(audit.items())),
        lowband_sent_to_review_pile=len(failed_lowband_pile),
        splits={k: dict(n=len(v), speakers=len(set(r[0] for r in v)),
                        hours=round(sum(len(r[3]) for r in v) / 57600000.0, 4),
                        long_15s_plus=sum(len(r[3]) >= 16000 * 15 for r in v))
                for k, v in sorted(groups.items())},
        train_punct_by_src={src: punct_metrics(txts) for src, txts in sorted(train_texts_by_src.items())},
    )
    (out_dir / "teacher_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 1 V5 TEACHER AUDIT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return groups, summary


# =============================================================================
# STAGE 2: EPOCH SAMPLING (#4 10% TTS cap, #6 lowband IELTS upweight, #9 VN dominant!)
# =============================================================================
def build_epoch_rows(real_rows, tts_rows, epoch: int, rng: random.Random, include_tts: bool):
    by_src = collections.defaultdict(list)
    for r in real_rows:
        by_src[r[4]].append(r)
    chosen = []
    for src, items in sorted(by_src.items()):
        items = list(items)
        rng.shuffle(items)
        if src == "L2-ARCTIC":
            cap = min(len(items), 420)  # <= 10%
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        elif src == "VN-TEDx":
            # Cap TEDx to ~650/ep (~16% instead of 33%) so heavier accents dominate (#6)
            cap = min(len(items), 650)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        elif src == "EdAcc":
            chosen.extend(items); chosen.extend(items)  # 2x real Vietnamese conversation
        elif src == "VN-Tech":
            chosen.extend(items); chosen.extend(items)  # 2x real Vietnamese coding/tech
        elif src == "VN-IELTS-LowBand":
            chosen.extend(items); chosen.extend(items[: int(len(items) * 0.8)])  # 1.8x heavy Band 4.0-5.5 (#6)
        elif src == "VN-IELTS-Student":
            chosen.extend(items); chosen.extend(items[: len(items) // 2])  # 1.5x examiner-free IELTS
        elif src == "EdAcc-OtherL1":
            # Cap to ~600/ep (~15% of epoch so Vietnamese stays strictly dominant ~75%+!) (#9)
            cap = min(len(items), 600)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        else:
            chosen.extend(items)

    # #4: Start synthetic TTS at ~10% of each round (ONLY in v5_real_plus_tts variant!)
    if include_tts and tts_rows:
        tts_cap = min(len(tts_rows), max(1, int(len(chosen) * 0.11)))  # ~10% of total epoch
        tts_pool = list(tts_rows)
        rng.shuffle(tts_pool)
        start = ((epoch - 1) * tts_cap) % max(1, len(tts_pool))
        chosen.extend((tts_pool + tts_pool)[start:start + tts_cap])

    rng.shuffle(chosen)
    return chosen


def training_batch(proc, batch, device, dtype, rng: random.Random, np_rng: np.random.Generator, do_aug: bool = True):
    prompts, ends, waves = [], [], []
    for idx_b, r in enumerate(batch):
        is_tts = (r[4] == "VieNeu-TTS-Coding")
        ctx_str = make_dynamic_context(r[2], rng) if (do_aug or idx_b == 0) else ""
        auto_lang = (rng.random() < 0.70) if do_aug else (idx_b % 2 == 0)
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
        waves.append(augment_wave(r[3], rng, np_rng, is_tts=is_tts) if do_aug else r[3])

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
        f"  [{name}] sym_WER={sym.wer*100:.2f}% nofill={nf.wer*100:.2f}% "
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


def train_variant(variant_name: str, real_rows, tts_rows, val_rows, model_path: str, out_dir: Path,
                  gpu_id: int, include_tts: bool, base_val_commas: float, is_kaggle: bool,
                  load_barrier: threading.Barrier = None):
    vdir = out_dir / variant_name
    vdir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{gpu_id}" if (is_kaggle or torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    if device == "cpu":
        torch.set_num_threads(6)

    print(f"\n[{variant_name} on {device}] include_tts={include_tts}, dtype={dtype}", flush=True)
    with LOAD_LOCK:
        asr = Qwen3ASRModel.from_pretrained(
            str(model_path), dtype=dtype, device_map=device,
            attn_implementation="sdpa", max_new_tokens=220, max_inference_batch_size=8,
        )
    if load_barrier is not None:
        load_barrier.wait()

    # Keep audio_plus_llm on BOTH v5 variants (#5: LLM learns minimal-pair disambiguation from context!)
    target_regex = (
        r"(audio_tower\.(layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc[12])|proj[12])"
        r"|model\.layers\.(1[6-9]|2[0-7])\.self_attn\.(q_proj|k_proj|v_proj|o_proj))"
    )
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=target_regex,
        rank_pattern={r".*model\.layers\..*": 8},
        alpha_pattern={r".*model\.layers\..*": 16},
    )
    net = get_peft_model(asr.model.thinker, cfg)
    net.print_trainable_parameters()

    llm_backbone = net.base_model.model.model
    llm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    audio_params = [p for n, p in net.named_parameters() if p.requires_grad and "audio_tower" in n]
    llm_params = [p for n, p in net.named_parameters() if p.requires_grad and "audio_tower" not in n]
    param_groups = [
        {"params": audio_params, "lr": AUDIO_LR, "peak_lr": AUDIO_LR},
        {"params": llm_params, "lr": LLM_LR, "peak_lr": LLM_LR},
    ]
    all_params = audio_params + llm_params
    opt = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    use_fp16 = (device.startswith("cuda") and dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16, init_scale=128)

    rng = random.Random(SEED + (31 if include_tts else 0))
    np_rng = np.random.default_rng(SEED + (31 if include_tts else 0))
    n_epochs = EPOCHS if is_kaggle else 1
    epoch_plans = [
        build_epoch_rows(real_rows, tts_rows, ep, rng, include_tts) if is_kaggle else (list(real_rows) + (list(tts_rows[:1]) if include_tts else []))
        for ep in range(1, n_epochs + 1)
    ]
    eff_bs = 16 if is_kaggle else 2
    total_steps = sum(math.ceil(len(plan) / eff_bs) for plan in epoch_plans)
    warmup_steps = max(1, int(total_steps * 0.05))
    tts_counts = [sum(1 for r in p if r[4] == "VieNeu-TTS-Coding") for p in epoch_plans]
    print(f"[{variant_name}] {n_epochs} epochs, clips/ep={[len(p) for p in epoch_plans]} (tts={tts_counts}), {total_steps} steps", flush=True)

    start = time.monotonic()
    global_step, skipped = 0, 0
    log, epoch_vals = [], {}
    best_val_obj, best_epoch = 1e9, 0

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
                with torch.autocast("cuda", dtype=dtype, enabled=device.startswith("cuda")):
                    loss = net(**x, use_cache=False).loss * (len(mb) / len(group))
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
                mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["peak_lr"] * mult
            scaler.step(opt)
            scaler.update()

            log.append(dict(step=global_step, epoch=ep_idx, loss=round(total_loss, 4), lr=opt.param_groups[0]["lr"],
                            grad=float(norm) if torch.isfinite(norm) else None))
            if global_step == 1 or global_step % 40 == 0 or global_step == total_steps:
                print(f"  [{variant_name}] step {global_step}/{total_steps} ep={ep_idx} loss={total_loss:.4f} grad={norm:.2f} elapsed={time.monotonic()-start:.0f}s", flush=True)

        assert all(torch.isfinite(p).all() for p in all_params), f"Non-finite weights in {variant_name}"
        ep_dir = vdir / f"adapter_ep{ep_idx}"
        net.save_pretrained(ep_dir, save_embedding_layers=False)
        (vdir / "training.json").write_text(json.dumps(log), encoding="utf-8")

        # STRICT REAL-SPEECH VAL SELECTION (#4, #7, #19)
        llm_backbone.gradient_checkpointing_disable()
        net.eval()
        asr.model.thinker = net.get_base_model()
        print(f"[{variant_name}] --- REAL-SPEECH VAL EVAL EPOCH {ep_idx} ---", flush=True)
        v_forced = eval_split(asr, val_rows, f"val_ep{ep_idx}_forced", vdir, language="English", context="")
        v_auto = eval_split(asr, val_rows, f"val_ep{ep_idx}_auto", vdir, language=None, context="")
        comma_ratio = v_auto["punct"]["commas_100w"] / max(1.0, base_val_commas)
        val_obj = 0.45 * v_forced["sym_clean_wer"] + 0.55 * v_auto["sym_clean_wer"] + 0.04 * max(0.0, 0.75 - comma_ratio)
        epoch_vals[f"epoch_{ep_idx}"] = dict(forced=v_forced, auto=v_auto, comma_ratio=round(comma_ratio, 3), val_obj=round(val_obj, 5))
        print(f"  [{variant_name}] ep{ep_idx} real_val_obj={val_obj:.5f} (comma_ratio={comma_ratio:.2f}, best={best_val_obj:.5f})", flush=True)

        if val_obj < best_val_obj or best_epoch == 0:
            best_val_obj = val_obj
            best_epoch = ep_idx
            best_dir = vdir / "adapter"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(ep_dir, best_dir)

    res = dict(
        variant=variant_name, include_tts=include_tts, best_epoch=best_epoch,
        best_val_obj=round(best_val_obj, 5), steps=global_step, skipped_steps=skipped,
        trainable_parameters=sum(p.numel() for p in all_params),
        seconds=round(time.monotonic() - start, 1),
        epoch_vals=epoch_vals,
    )
    (vdir / "val_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{variant_name}] FINISHED in {res['seconds']}s | best_epoch={best_epoch} | real_val_obj={best_val_obj:.5f}", flush=True)
    return res


def run_full_test_suite(asr, groups, label: str, out_dir: Path):
    """Evaluate ALL 6 untouched test splits across real settings (#4, #5, #8, #9, #10)."""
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
        # #8: Tail-silence stress check on test_conv (does +0.5s silence recover dropped tail words?)
        if split_name == "test_conv":
            suite[split_name]["auto_padded_tail_05s"] = eval_split(
                asr, rows, f"{label}_{split_name}_pad05", out_dir,
                language=None, context="", pad_tail_sec=0.5,
            )
    return suite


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
        raw_parquet = next(src.rglob("vi_english17_v5_raw.parquet"))
        model_path = str(next(p.parent for p in src.rglob("revision.txt") if p.read_text().strip() == REV))
        device, dtype, is_kaggle = "cuda:0", torch.float16, True
        print("KAGGLE V5 on", torch.cuda.get_device_name(0), "x", torch.cuda.device_count(), flush=True)
        for fn in ("teacher_whisper.json", "teacher_base_qwen.json"):
            hit = next(src.rglob(fn), None)
            if hit is not None and not (OUT / fn).exists():
                shutil.copyfile(hit, OUT / fn)
                print(f"[CACHE] Seeded {fn} from {hit}", flush=True)
    else:
        raw_parquet = args.data or Path("data17_v5/vi_english17_v5_raw.parquet")
        model_path = args.model or "model17"
        device, dtype, is_kaggle = "cpu", torch.float32, False
        torch.set_num_threads(6)
        print("LOCAL CPU SMOKE TEST V5", flush=True)

    if (raw_parquet.parent / "CREDITS.txt").exists():
        shutil.copyfile(raw_parquet.parent / "CREDITS.txt", OUT / "CREDITS.txt")

    groups, teacher_summary = run_teacher_fusion(raw_parquet, model_path, OUT, is_kaggle)
    if not is_kaggle:
        groups = {k: v[:2] for k, v in groups.items() if v}

    print("\n=== BASELINE EVAL (VAL + 6 UNTOUCHED TEST SPLITS) ===", flush=True)
    asr_base = Qwen3ASRModel.from_pretrained(
        model_path, dtype=dtype, device_map=device,
        attn_implementation="sdpa", max_new_tokens=220, max_inference_batch_size=8,
    )
    base_val_forced = eval_split(asr_base, groups["val"], "base_val_forced", OUT, language="English", context="")
    base_val_auto = eval_split(asr_base, groups["val"], "base_val_auto", OUT, language=None, context="")
    base_val_commas = base_val_auto["punct"]["commas_100w"]
    base_test = run_full_test_suite(asr_base, groups, "base", OUT)
    del asr_base
    if is_kaggle:
        torch.cuda.empty_cache()

    # Stage 2: Parallel T4 x2 Ablation — v5_real_only (cuda:0) vs v5_real_plus_tts (cuda:1) (#4)
    print("\n=== STAGE 2: PARALLEL V5 ABLATION (REAL-ONLY vs REAL + 10% VIENEU-TTS) ===", flush=True)
    if is_kaggle and torch.cuda.device_count() >= 2:
        errs = []
        results_box = {}
        barrier = threading.Barrier(2)
        def run_var(vname, gid, inc_tts):
            try:
                torch.cuda.set_device(gid)
                results_box[vname] = train_variant(
                    vname, groups["train"], groups.get("train_tts", []), groups["val"],
                    model_path, OUT, gid, inc_tts, base_val_commas, True, load_barrier=barrier,
                )
            except Exception as ex:
                errs.append((vname, ex)); raise
        t0 = threading.Thread(target=run_var, args=("v5_real_only", 0, False))
        t1 = threading.Thread(target=run_var, args=("v5_real_plus_tts", 1, True))
        t0.start(); t1.start()
        t0.join(); t1.join()
        if errs:
            raise RuntimeError(f"Variant training failed: {errs}")
        res_real, res_tts = results_box["v5_real_only"], results_box["v5_real_plus_tts"]
    else:
        res_real = train_variant("v5_real_only", groups["train"], groups.get("train_tts", []), groups["val"], model_path, OUT, 0, False, base_val_commas, is_kaggle)
        res_tts = train_variant("v5_real_plus_tts", groups["train"], groups.get("train_tts", []), groups["val"], model_path, OUT, 0, True, base_val_commas, is_kaggle)

    # STRICT REAL-SPEECH VAL GATING (#4): Keep TTS ONLY if real-speech val_obj improves or matches!
    winner = res_tts if res_tts["best_val_obj"] <= res_real["best_val_obj"] else res_real
    win_name = winner["variant"]
    print(f"\n=== REAL-SPEECH VAL WINNER: {win_name} (real_only={res_real['best_val_obj']} vs real+10%tts={res_tts['best_val_obj']}) ===", flush=True)

    best_src = OUT / win_name / "adapter"
    best_dst = OUT / "adapter"
    if best_dst.exists():
        shutil.rmtree(best_dst)
    shutil.copytree(best_src, best_dst)
    cfg_p = best_dst / "adapter_config.json"
    acfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    acfg["base_model_name_or_path"] = BASE
    acfg["task_type"] = "CAUSAL_LM"
    cfg_p.write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")

    # Stage 3: Final untouched test evaluation of BOTH variants across all 6 splits!
    print("\n=== STAGE 3: FINAL UNTOUCHED TEST SUITE (6 SPLITS x 3 MODES) ===", flush=True)
    test_results = {}
    for vname in (win_name, "v5_real_plus_tts" if win_name == "v5_real_only" else "v5_real_only"):
        asr_t = Qwen3ASRModel.from_pretrained(
            model_path, dtype=dtype, device_map=device,
            attn_implementation="sdpa", max_new_tokens=220, max_inference_batch_size=8,
        )
        wrapper = PeftModel.from_pretrained(asr_t.model.thinker, str(OUT / vname / "adapter"))
        asr_t.model.thinker = wrapper.get_base_model()
        asr_t.model.eval()
        with wrapper.disable_adapter():
            _ = asr_t.transcribe(audio=[(groups["val"][0][3], 16000)], language="English")
        test_results[vname] = run_full_test_suite(asr_t, groups, vname, OUT)
        del wrapper, asr_t
        if is_kaggle:
            torch.cuda.empty_cache()

    metrics = dict(
        version="v5_peer_audit_complete",
        base=BASE,
        revision=REV,
        seed=SEED,
        teacher_summary=teacher_summary,
        base_val=dict(forced=base_val_forced, auto=base_val_auto),
        base_test=base_test,
        ablation=dict(v5_real_only=res_real, v5_real_plus_tts=res_tts),
        val_selected_winner=win_name,
        winner_test=test_results[win_name],
        all_variant_tests=test_results,
    )
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nFINISHED V5! Winner:", win_name, flush=True)


if __name__ == "__main__":
    main()
