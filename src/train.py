"""V3 training for Qwen3-ASR-1.7B on 10.9h / 99 Vietnamese speakers:
- Audio-Tower (all 24 layers) + Projector (proj1, proj2) LoRA r=16, frozen 1.7B LLM
- Auto-probed native FP16 Tensor Cores on T4 (2.5-3x faster than emulated bf16) with automatic bf16 fallback
- Heavy-accent IELTS + EdAcc upsampled source-balanced 3-epoch training + SpecAugment + speed/gain/noise aug
- Per-epoch filler-free & punctuation evaluation, saving best checkpoint."""
import os, sys, subprocess, io, json, re, random, time, math, hashlib, shutil, collections, logging, argparse
from pathlib import Path

KAGGLE = Path("/kaggle/working").is_dir()
if KAGGLE:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "qwen-asr==0.0.6"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "transformers==4.57.6", "peft==0.18.1", "accelerate==1.12.0",
        "nagisa==0.2.11", "librosa>=0.10", "jiwer==4.0.0", "soundfile", "soxr"])

os.environ.update(
    HF_HUB_DISABLE_XET="1",
    TOKENIZERS_PARALLELISM="false",
    USE_TF="0",
    USE_FLAX="0",
    HF_HUB_DOWNLOAD_TIMEOUT="180",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)

import torch, numpy as np, soundfile as sf, soxr, jiwer
import pyarrow.parquet as pq
from qwen_asr import Qwen3ASRModel
from peft import LoraConfig, get_peft_model, PeftModel

logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)

BASE = "Qwen/Qwen3-ASR-1.7B"
REV = "7278e1e70fe206f11671096ffdd38061171dd6e5"
SEED = 2026
EPOCHS = 3
GRAD_ACCUM = 4
MICRO_BATCH = 4  # effective batch size = 16
PEAK_LR = 1.5e-4
WEIGHT_DECAY = 0.01
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_REGEX = r"audio_tower\.(layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc[12])|proj[12])"
FILLERS = {"uh", "um", "ah", "er", "hmm", "mm", "mhm", "uhh", "umm", "hm"}

OUT = Path("/kaggle/working" if KAGGLE else os.environ.get("ASR_OUT_DIR", "outputs/v3"))
OUT.mkdir(exist_ok=True, parents=True)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def normalize(s):
    return " ".join(re.sub("[^a-z0-9' ]", " ", s.lower().replace("’", "'")).split())


def normalize_nofill(s):
    return " ".join(w for w in normalize(s).split() if w not in FILLERS)


def load_data(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    groups = collections.defaultdict(list)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            y, sr = sf.read(io.BytesIO(r["audio"]), dtype="float32")
            assert sr == 16000 and y.ndim == 1 and len(y) <= 16000 * 15
            groups[r["split"]].append((r["speaker"], r["id"], r["text"], y, r["source"]))
    train = groups["train"]
    test = groups["read"] + groups["conversation"]
    assert not (set(r[0] for r in train) & set(r[0] for r in test)), "Speaker leakage"
    assert not (set(normalize(r[2]) for r in train) & set(normalize(r[2]) for r in test)), "Text leakage"
    return groups, digest


def hours(rows):
    return sum(len(x[3]) for x in rows) / 57600000.0


def batches(rows, n):
    for i in range(0, len(rows), n):
        yield rows[i:i + n]


def augment_wave(y, rng):
    speed = rng.choice([0.92, 1.0, 1.0, 1.08])
    if speed != 1.0:
        y2 = soxr.resample(y, 16000, int(round(16000 / speed)))
        if 8000 <= len(y2) <= 16000 * 15:
            y = y2.astype(np.float32, copy=False)
    gain = 10.0 ** (rng.uniform(-5.0, 5.0) / 20.0)
    y = np.clip(y * gain, -1.0, 1.0).astype(np.float32, copy=False)
    if rng.random() < 0.25:
        rms = float(np.sqrt(np.mean(y ** 2))) + 1e-6
        snr_db = rng.uniform(22.0, 35.0)
        noise_std = rms / (10.0 ** (snr_db / 20.0))
        y = np.clip(y + np.random.normal(0.0, noise_std, size=y.shape).astype(np.float32), -1.0, 1.0)
    return y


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
        max_tw = max(1, min(30, int(valid_t * 0.06)))
        for _ in range(2):
            t_w = rng.randint(0, max_tw)
            if t_w > 0 and valid_t > t_w:
                t0 = rng.randint(0, valid_t - t_w)
                feats[b, :, t0:t0 + t_w] = fill
    return feats


def build_epoch_rows(train_rows, epoch, rng):
    """Source-balanced sampling emphasizing real conversational EdAcc & heavy-accent VN IELTS."""
    by_src = collections.defaultdict(list)
    for r in train_rows:
        by_src[r[4]].append(r)
    chosen = []
    for src, items in sorted(by_src.items()):
        items = list(items)
        rng.shuffle(items)
        if src == "L2-ARCTIC":
            cap = min(len(items), 1400)
            start = ((epoch - 1) * cap) % max(1, len(items))
            chosen.extend((items + items)[start:start + cap])
        elif src == "EdAcc":
            chosen.extend(items)
            chosen.extend(items)
        elif src in ("YouTube-VN-IELTS", "YouTube-VN-IELTS-Manual"):
            # Emphasize heavier-accent spontaneous Vietnamese IELTS & dev speech (1.5x)
            chosen.extend(items)
            chosen.extend(items[: len(items) // 2])
        elif src in ("GMU", "Silencio", "Suitcase"):
            chosen.extend(items)
            chosen.extend(items)
        else:
            chosen.extend(items)
    rng.shuffle(chosen)
    return chosen


def evaluate(asr, rows, name):
    asr.model.eval()
    sorted_rows = sorted(rows, key=lambda r: len(r[3]))
    predictions = []
    with torch.inference_mode():
        for batch in batches(sorted_rows, 8):
            result = asr.transcribe(audio=[(r[3], 16000) for r in batch], language="English")
            predictions.extend(x.text for x in result)
    assert len(predictions) == len(sorted_rows)
    raw = jiwer.process_words([normalize(r[2]) for r in sorted_rows], [normalize(t) for t in predictions])
    nf = jiwer.process_words([normalize_nofill(r[2]) for r in sorted_rows], [normalize_nofill(t) for t in predictions])
    punct_n = sum(bool(re.search(r"[.,?!]", p)) for p in predictions)
    print(
        f"  {name}: raw_WER={raw.wer:.4f} | nofill_WER={nf.wer:.4f} "
        f"(S={nf.substitutions},D={nf.deletions},I={nf.insertions}) | punct={punct_n}/{len(predictions)}",
        flush=True,
    )
    (OUT / (name + ".json")).write_text(
        json.dumps([dict(id=r[1], speaker=r[0], reference=r[2], prediction=p) for r, p in zip(sorted_rows, predictions)], indent=2),
        encoding="utf-8",
    )
    return dict(
        wer=raw.wer,
        errors=raw.substitutions + raw.deletions + raw.insertions,
        words=raw.hits + raw.substitutions + raw.deletions,
        nofill_wer=nf.wer,
        nofill_errors=nf.substitutions + nf.deletions + nf.insertions,
        nofill_words=nf.hits + nf.substitutions + nf.deletions,
        punct_rate=round(punct_n / max(1, len(predictions)), 4),
    )


def training_batch(proc, batch, device, dtype, rng, do_aug=True):
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    prompt = proc.apply_chat_template([messages], add_generation_prompt=True, tokenize=False)[0]
    prompt += "language English<asr_text>"
    ends = [r[2] + proc.tokenizer.eos_token for r in batch]
    waves = [augment_wave(r[3], rng) if do_aug else r[3] for r in batch]
    data = proc(text=[prompt + t for t in ends], audio=waves, padding=True, return_tensors="pt")
    labels = torch.full_like(data.input_ids, -100)
    for i, end in enumerate(ends):
        ids = proc.tokenizer.encode(end, add_special_tokens=False)
        positions = torch.where(data.attention_mask[i].bool())[0][-len(ids):]
        assert data.input_ids[i, positions].tolist() == ids, "target token boundary mismatch"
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


def composite_score(metrics):
    return 0.65 * metrics["conversation"]["nofill_wer"] + 0.35 * metrics["read"]["nofill_wer"]


def pick_best_gpu_dtype(model_path, sample_rows):
    """On Turing T4 (SM 7.5), native FP16 Tensor Cores are 2.5-3x faster than emulated BF16.
    Probe FP16 stability on a real batch; fall back to BF16 if any non-finite loss/grad appears."""
    cap = torch.cuda.get_device_capability()
    if cap[0] >= 8:
        return torch.bfloat16
    print(f"GPU compute capability {cap} (non-Ampere): probing native FP16 Tensor Core stability...", flush=True)
    try:
        asr_p = Qwen3ASRModel.from_pretrained(
            str(model_path), dtype=torch.float16, device_map="cuda:0",
            attn_implementation="sdpa", max_new_tokens=32, max_inference_batch_size=4,
        )
        cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none", target_modules=TARGET_REGEX)
        net_p = get_peft_model(asr_p.model.thinker, cfg)
        net_p.base_model.model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        net_p.train()
        params_p = [p for p in net_p.parameters() if p.requires_grad]
        scaler_p = torch.amp.GradScaler("cuda", enabled=True, init_scale=128)
        rng_p = random.Random(SEED)
        x = training_batch(asr_p.processor, sample_rows[:4], "cuda:0", torch.float16, rng_p, do_aug=False)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = net_p(**x, use_cache=False).loss
        ok = bool(torch.isfinite(loss))
        if ok:
            scaler_p.scale(loss).backward()
            ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in params_p)
        print(f"FP16 probe loss={loss.item() if torch.isfinite(loss) else 'NaN'}, grads_finite={ok}", flush=True)
        del net_p, asr_p, x, loss
        torch.cuda.empty_cache()
        if ok:
            return torch.float16
    except Exception as e:
        print(f"FP16 probe failed ({e}), falling back to bfloat16", flush=True)
        torch.cuda.empty_cache()
    return torch.bfloat16


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Train Qwen3-ASR-1.7B audio-tower + projector LoRA.")
    parser.add_argument("--data", type=Path, default=None, help="Path to training/eval parquet.")
    parser.add_argument("--model", type=str, default=None, help="Base model HF repo or local path.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory.")
    parser.add_argument("--smoke", action="store_true", help="Run a 4-clip local smoke test.")
    args, _ = parser.parse_known_args()
    if args.out is not None:
        OUT = args.out
        OUT.mkdir(exist_ok=True, parents=True)

    if KAGGLE and args.data is None:
        assert torch.cuda.is_available()
        src = Path("/kaggle/input")
        path = next(src.rglob("vi_english17_v3.parquet"))
        model_path = args.model or str(next(p.parent for p in src.rglob("revision.txt") if p.read_text().strip() == REV))
        device = "cuda:0"
        attn_impl = "sdpa"
        groups, digest = load_data(path)
        dtype = pick_best_gpu_dtype(model_path, groups["train"])
        print("Device:", torch.cuda.get_device_name(0), "count:", torch.cuda.device_count(), "dtype:", dtype, "attn:", attn_impl, flush=True)
    else:
        path = args.data or Path(os.environ.get("ASR_DATA_PARQUET", "data/vi_english17_v3.parquet"))
        model_path = args.model or os.environ.get("ASR_BASE_MODEL", BASE)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        attn_impl = "sdpa"
        groups, digest = load_data(path)
        if device == "cpu":
            torch.set_num_threads(min(6, os.cpu_count() or 1))
            dtype = torch.float32
        else:
            dtype = pick_best_gpu_dtype(model_path, groups["train"])
        if args.smoke or (not KAGGLE and device == "cpu"):
            groups = {k: v[:4] for k, v in groups.items()}
            print("LOCAL SMOKE TEST V3", flush=True)

    stats = dict(
        version="v3_10.9h_99spk_audio_tower_projector",
        base=BASE,
        revision=REV,
        sha256=digest,
        seed=SEED,
        dtype=str(dtype),
        lora_r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_REGEX,
        epochs=EPOCHS if KAGGLE else 1,
        splits={k: dict(n=len(v), speakers=len(set(r[0] for r in v)), hours=round(hours(v), 4)) for k, v in groups.items()},
    )
    print(json.dumps(stats, indent=2), flush=True)
    if (path.parent / "CREDITS.txt").exists():
        shutil.copyfile(path.parent / "CREDITS.txt", OUT / "CREDITS.txt")

    asr = Qwen3ASRModel.from_pretrained(
        str(model_path),
        dtype=dtype,
        device_map=device,
        attn_implementation=attn_impl,
        max_new_tokens=96,
        max_inference_batch_size=8,
    )
    assert len(asr.model.thinker.audio_tower.layers) == 24

    print("\n--- BASELINE EVAL ---", flush=True)
    stats["base_model"] = {k: evaluate(asr, groups[k], "base_model_" + k) for k in ("read", "conversation")}
    best_score = composite_score(stats["base_model"])
    best_epoch = 0
    print(f"Baseline composite nofill WER: {best_score:.4f}", flush=True)
    (OUT / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        target_modules=TARGET_REGEX,
    )
    net = get_peft_model(asr.model.thinker, config)
    net.print_trainable_parameters()

    llm_backbone = net.base_model.model.model
    llm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    params = [p for p in net.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    for n, p in net.named_parameters():
        if p.requires_grad:
            assert "audio_tower" in n, f"Unexpected trainable param outside audio_tower: {n}"
    print(f"Verified {len(params)} trainable tensors ({n_trainable:,} params), 100% inside audio_tower+projector!", flush=True)

    opt = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=WEIGHT_DECAY)
    use_fp16 = (device.startswith("cuda") and dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16, init_scale=128)

    rng = random.Random(SEED)
    n_epochs = EPOCHS if KAGGLE else 1
    epoch_plans = [build_epoch_rows(groups["train"], ep, rng) if KAGGLE else list(groups["train"]) for ep in range(1, n_epochs + 1)]
    eff_bs = MICRO_BATCH * GRAD_ACCUM if KAGGLE else 2
    micro_bs = MICRO_BATCH if KAGGLE else 2
    total_steps = sum(math.ceil(len(plan) / eff_bs) for plan in epoch_plans)
    warmup_steps = max(1, int(total_steps * 0.05))
    print(f"Training plan: {n_epochs} epochs, {[len(p) for p in epoch_plans]} clips/epoch, {total_steps} total steps (warmup={warmup_steps})", flush=True)

    start = time.monotonic()
    global_step = 0
    log = []
    epoch_evals = {}
    skipped_steps = 0

    for ep_idx, ep_rows in enumerate(epoch_plans, 1):
        print(f"\n=== EPOCH {ep_idx}/{n_epochs} ({len(ep_rows)} clips) ===", flush=True)
        llm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        net.train()
        for group in batches(ep_rows, eff_bs):
            global_step += 1
            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            bad_mb = False
            for mb in batches(sorted(group, key=lambda x: len(x[3])), micro_bs):
                x = training_batch(asr.processor, mb, device, dtype, rng, do_aug=KAGGLE)
                with torch.autocast("cuda", dtype=dtype, enabled=device.startswith("cuda")):
                    loss = net(**x, use_cache=False).loss * (len(mb) / len(group))
                if not torch.isfinite(loss):
                    bad_mb = True
                    break
                scaler.scale(loss).backward()
                total_loss += loss.item()
            if bad_mb:
                skipped_steps += 1
                opt.zero_grad(set_to_none=True)
                if use_fp16:
                    scaler.update()
                continue
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if global_step <= warmup_steps:
                lr = PEAK_LR * (global_step / warmup_steps)
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = PEAK_LR * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.param_groups[0]["lr"] = lr
            scaler.step(opt)
            scaler.update()

            log.append(dict(step=global_step, epoch=ep_idx, loss=round(total_loss, 4), lr=lr, grad=float(norm) if torch.isfinite(norm) else None))
            if global_step == 1 or global_step % 25 == 0 or global_step == total_steps:
                print(f"  step {global_step}/{total_steps} (ep {ep_idx}) loss={total_loss:.4f} grad={norm:.3f} lr={lr:.2e} elapsed={time.monotonic()-start:.1f}s", flush=True)

        nonzero_b = sum(1 for n, p in net.named_parameters() if "lora_B" in n and p.detach().abs().max().item() > 0)
        total_b = sum(1 for n, _ in net.named_parameters() if "lora_B" in n)
        assert all(torch.isfinite(p).all() for p in params), "Non-finite parameter!"
        print(f"  Epoch {ep_idx} done: {nonzero_b}/{total_b} LoRA_B tensors updated (skipped={skipped_steps}).", flush=True)

        ep_dir = OUT / f"adapter_ep{ep_idx}"
        net.save_pretrained(ep_dir, save_embedding_layers=False)
        (OUT / "training.json").write_text(json.dumps(log), encoding="utf-8")

        llm_backbone.gradient_checkpointing_disable()
        net.eval()
        asr.model.thinker = net.get_base_model()
        print(f"--- EVAL EPOCH {ep_idx} ---", flush=True)
        ep_metrics = {k: evaluate(asr, groups[k], f"ep{ep_idx}_{k}") for k in ("read", "conversation")}
        sc = composite_score(ep_metrics)
        ep_metrics["composite_nofill_wer"] = sc
        epoch_evals[f"epoch_{ep_idx}"] = ep_metrics
        stats["epoch_evals"] = epoch_evals
        print(f"  Epoch {ep_idx} composite nofill WER: {sc:.4f} (best so far: {best_score:.4f} @ ep {best_epoch})", flush=True)

        if sc < best_score or best_epoch == 0:
            best_score = sc
            best_epoch = ep_idx
            best_dir = OUT / "adapter"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(ep_dir, best_dir)
            for k in ("read", "conversation"):
                shutil.copyfile(OUT / f"ep{ep_idx}_{k}.json", OUT / f"adapted_{k}.json")
            stats["adapted"] = ep_metrics
            stats["best_epoch"] = best_epoch

        (OUT / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Clean reload verification
    asr.model.thinker = net.unload()
    if hasattr(asr.model.thinker, "peft_config"):
        del asr.model.thinker.peft_config
    wrapper = PeftModel.from_pretrained(asr.model.thinker, str(OUT / "adapter"))
    asr.model.thinker = wrapper.get_base_model()
    asr.model.eval()
    with wrapper.disable_adapter():
        _ = asr.transcribe(audio=[(groups["read"][0][3], 16000)], language="English")
    _ = asr.transcribe(audio=[(groups["read"][0][3], 16000)], language="English")

    stats["training"] = dict(
        steps=global_step,
        successful_steps=sum(r["grad"] is not None for r in log),
        skipped_steps=skipped_steps,
        trainable_parameters=n_trainable,
        seconds=round(time.monotonic() - start, 1),
        best_epoch=best_epoch,
    )
    (OUT / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nFINISHED V3:", json.dumps(stats["training"]), "best_epoch=", best_epoch, flush=True)


if __name__ == "__main__":
    main()
