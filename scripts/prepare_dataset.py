"""Build clean, expanded, punctuated, leak-free v2 dataset for Qwen3-ASR-1.7B."""
import io, re, json, random, hashlib, zipfile, collections
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
import soundfile as sf
import pyarrow as pa
import pyarrow.parquet as pq
import sherpa_onnx

ROOT = Path("run17_v2")
DATA_V2 = Path("data17_v2")
DATA_V2.mkdir(exist_ok=True)
ROOT.mkdir(exist_ok=True)

FILLERS = {"uh", "um", "ah", "er", "hmm", "mm", "mhm", "uhh", "umm", "hm"}
QUESTION_STARTERS = ("what", "where", "when", "why", "who", "how", "do", "does", "did", "are", "is", "was", "were", "can", "could", "would", "will", "have", "has", "did")

def norm(text):
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("’", "'")).split())

def norm_word(w):
    return re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'"))

def clean_edacc_words(raw_text):
    """Strip <event> tags and pure hesitation fillers while keeping every lexical word."""
    s = re.sub(r"<[^>]+>", " ", raw_text)
    s = s.replace("’", "'")
    toks = []
    for w in s.split():
        nw = norm_word(w)
        if not nw or nw in FILLERS:
            continue
        # Keep original word (preserve Vietnamese proper names like Quảng Ninh if ASCII-ish, else clean)
        toks.append((nw, w.lower()))
    return toks

def smart_case_and_punct(words_lower, parakeet_words=None):
    """Transfer casing/punctuation from Parakeet on exact word matches without changing any reference word."""
    if not words_lower:
        return ""
    out = list(words_lower)
    if parakeet_words:
        ref_n = [norm_word(w) for w in out]
        hyp_n = [w[0] for w in parakeet_words]
        sm = SequenceMatcher(None, ref_n, hyp_n, autojunk=False)
        for i, j, n in sm.get_matching_blocks():
            for k in range(n):
                out[i + k] = parakeet_words[j + k][1]
    # Basic English casing for standalone 'i' and contractions
    fixed = []
    for idx, w in enumerate(out):
        if re.fullmatch(r"i('m|'ve|'ll|'d)?[.,?!;:]*", w):
            w = "I" + w[1:]
        fixed.append(w)
    text = " ".join(fixed).strip()
    text = re.sub(r"\s+([.,?!;:])", r"\1", text)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    # Clean trailing punctuation
    text = re.sub(r"[,;:]+$", "", text).strip()
    if text and text[-1] not in ".?!":
        first_w = norm_word(text.split()[0])
        if first_w in QUESTION_STARTERS and len(text.split()) >= 3:
            text += "?"
        else:
            text += "."
    return text

def load_cmu_arctic_punct():
    p = ROOT / "cmuarctic.data"
    mapping = {}
    if p.exists():
        for uid, txt in re.findall(r'\(\s*(arctic_[ab]\d+)\s+"([^"]+)"\s*\)', p.read_text(encoding="utf-8")):
            mapping[uid] = " ".join(txt.split())
    return mapping

def load_gmu_punct_words():
    # Official punctuated GMU Stella passage
    stella = (
        "Please call Stella. Ask her to bring these things with her from the store: "
        "Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob. "
        "We also need a small plastic snake and a big toy frog for the kids. "
        "She can scoop these things into three red bags, and we will go meet her Wednesday at the train station."
    )
    return [(norm_word(w), w) for w in stella.split() if norm_word(w)]

def run_parakeet_words(model, y, sr=16000):
    words = []
    chunk_s = 25
    for k in range(0, len(y), sr * chunk_s):
        seg = y[k:k + sr * chunk_s]
        if len(seg) < sr * 0.2:
            continue
        stream = model.create_stream()
        stream.accept_waveform(sr, seg)
        model.decode_stream(stream)
        cur = []
        for tok, ts in zip(stream.result.tokens, stream.result.timestamps):
            if not cur or tok.startswith(" "):
                cur.append([tok.strip(), k / sr + ts, k / sr + ts])
            else:
                cur[-1][0] += tok
                cur[-1][2] = k / sr + ts
        for raw_w, st, en in cur:
            nw = norm_word(raw_w)
            if nw:
                words.append((nw, raw_w, st, en))
    return words

def main():
    # 1. Load EXACT held-out test splits from v1 parquet (100% apples-to-apples evaluation!)
    out = []
    seen_sha = set()
    seen_ids = set()
    test_speakers = set()
    test_norm_texts = set()

    v1_table = pq.read_table("data17/vi_english17.parquet")
    for r in v1_table.to_pylist():
        if r["split"] in ("read", "conversation"):
            out.append(r)
            seen_sha.add(r["sha"])
            seen_ids.add(r["id"])
            test_speakers.add(r["speaker"])
            test_norm_texts.add(norm(r["text"]))
    print(f"Loaded exact v1 held-out eval: {len(out)} clips ({len(test_speakers)} speakers)", flush=True)

    def add_train(uid, speaker, source, label, text, audio_bytes):
        if uid in seen_ids or speaker in test_speakers:
            return False
        y, sr = sf.read(io.BytesIO(audio_bytes), dtype="int16")
        if sr != 16000 or y.ndim != 1 or not y.any():
            return False
        sec = len(y) / 16000.0
        if not (0.8 <= sec <= 15.0):
            return False
        sha = hashlib.sha256(y.tobytes()).hexdigest()
        if sha in seen_sha:
            return False
        text = " ".join(text.split())
        nt = norm(text)
        if not nt or "<|" in text or nt in test_norm_texts:
            return False
        if len(nt.split()) < 2 or len(nt.split()) > 65:
            return False
        seen_sha.add(sha)
        seen_ids.add(uid)
        out.append(dict(
            id=uid, speaker=speaker, source=source, label=label,
            text=text, seconds=round(sec, 4), split="train", sha=sha, audio=audio_bytes
        ))
        return True

    # Load Parakeet ONNX for EdAcc long-clip segmentation & punctuation alignment
    folder = Path(".testenv/parakeet")
    pk_model = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(folder / "tokens.txt"),
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        joiner=str(folder / "joiner.int8.onnx"),
        num_threads=6,
        model_type="nemo_transducer",
    )

    # 2. L2-ARCTIC train with official CMU ARCTIC human punctuation
    cmu_punct = load_cmu_arctic_punct()
    base = Path("corpus")
    corpus_rows = [json.loads(s) for s in (base / "all.jsonl").read_text(encoding="utf-8").splitlines()]
    n_l2 = 0
    for r in corpus_rows:
        if r["split"] != "train" or r["source"] != "L2-ARCTIC":
            continue
        # Extract arctic_aXXXX / arctic_bXXXX from id (e.g., HQTV-arctic_a0001)
        m = re.search(r"(arctic_[ab]\d+)", r["id"])
        txt = r["text"]
        if m and m.group(1) in cmu_punct:
            cand = cmu_punct[m.group(1)]
            if norm(cand) == norm(txt):
                txt = cand
            else:
                txt = txt.strip()
                if txt and txt[-1] not in ".?!":
                    txt += "."
        else:
            txt = txt.strip()
            if txt and txt[-1] not in ".?!":
                txt += "."
        if add_train(r["id"], r["speaker"], "L2-ARCTIC", "punctuated_script", txt, (base / r["file"]).read_bytes()):
            n_l2 += 1
    print(f"Added L2-ARCTIC (punctuated): {n_l2} clips", flush=True)

    # 3. Full EdAcc train from run17/inventory.jsonl (ALL 6 training speakers, including >14s clips cleanly split!)
    inv = [json.loads(s) for s in Path("run17/inventory.jsonl").read_text(encoding="utf-8").splitlines()]
    ed_train = [r for r in inv if r["source"] == "EdAcc" and r["speaker_partition"] == "train"]
    n_ed_short = 0
    n_ed_split = 0
    for r in ed_train:
        # Locate local flac file
        ed_stem = r["id"][3:] if r["id"].startswith("ed-") else r["id"]
        flac_path = Path("run17/edacc") / f"{ed_stem}.flac"
        if not flac_path.exists():
            continue
        cleaned = clean_edacc_words(r["text"])
        if len(cleaned) < 2:
            continue
        y, sr = sf.read(flac_path, dtype="float32")
        assert sr == 16000 and y.ndim == 1
        dur = len(y) / sr
        pk_words = run_parakeet_words(pk_model, y, sr)

        if 1.0 <= dur <= 14.5:
            txt = smart_case_and_punct([w[1] for w in cleaned], pk_words)
            if add_train(r["id"], r["speaker"], "EdAcc", "clean_human_edacc", txt, flac_path.read_bytes()):
                n_ed_short += 1
        elif dur > 14.5 and len(pk_words) >= 6:
            # Split long EdAcc conversational clips using Parakeet word timestamps aligned to human transcript!
            ref_n = [w[0] for w in cleaned]
            hyp_n = [w[0] for w in pk_words]
            sm = SequenceMatcher(None, ref_n, hyp_n, autojunk=False)
            # Build anchor map: ref_idx -> (pk_start, pk_end)
            anchors = {}
            for i, j, n in sm.get_matching_blocks():
                for k in range(n):
                    anchors[i + k] = (pk_words[j + k][2], pk_words[j + k][3])
            anchor_idxs = sorted(anchors.keys())
            if len(anchor_idxs) < 4:
                continue
            # Walk through cleaned words and cut chunks of ~6-13s at anchor points
            cur_start_i = anchor_idxs[0]
            while cur_start_i < len(cleaned):
                # Find first anchor >= cur_start_i
                start_a = next((idx for idx in anchor_idxs if idx >= cur_start_i), None)
                if start_a is None:
                    break
                t0 = anchors[start_a][0]
                # Find farthest anchor <= t0 + 12.5s
                best_end_a = start_a
                for idx in anchor_idxs:
                    if idx >= start_a and anchors[idx][1] - t0 <= 12.5:
                        best_end_a = idx
                if best_end_a - start_a >= 4:
                    t1 = anchors[best_end_a][1]
                    s0 = max(0.0, t0 - 0.18)
                    s1 = min(dur, t1 + 0.35)
                    if 1.5 <= (s1 - s0) <= 14.5:
                        seg_y = y[round(s0 * sr):round(s1 * sr)]
                        seg_words = [cleaned[k][1] for k in range(start_a, best_end_a + 1)]
                        seg_pk = [w for w in pk_words if s0 - 0.3 <= w[2] <= s1 + 0.3]
                        txt = smart_case_and_punct(seg_words, seg_pk)
                        buf = io.BytesIO()
                        sf.write(buf, seg_y, sr, format="FLAC", subtype="PCM_16")
                        uid = f"{r['id']}-chunk-{start_a}"
                        if add_train(uid, r["speaker"], "EdAcc", "split_human_edacc", txt, buf.getvalue()):
                            n_ed_split += 1
                cur_start_i = best_end_a + 1
    print(f"Added EdAcc (clean human): {n_ed_short} short + {n_ed_split} split chunks = {n_ed_short + n_ed_split} clips", flush=True)

    # 4. Suitcase stories (HQTV, THV, PNV)
    n_suit = 0
    with zipfile.ZipFile(".testenv/corpus/suitcase_corpus.zip") as z:
        for sp in ["HQTV", "THV", "PNV"]:
            wav, sr = sf.read(base / "audio" / f"story-{sp}.flac", dtype="float32")
            grid = z.read("suitcase_corpus/annotation/" + sp.lower() + ".TextGrid").decode().split("item [2]")[0]
            words = [(float(a), float(b), w.strip()) for a, b, w in re.findall(
                r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', grid) if norm(w)]
            for i in range(0, len(words), 16):
                group = words[i:i + 16]
                start = max(0.0, group[0][0] - 0.12, words[i - 1][1] if i else 0.0)
                end = min(group[-1][1] + 0.12, words[i + 16][0] if i + 16 < len(words) else len(wav) / sr)
                if not (1.0 <= end - start <= 14.0) or len(group) < 3:
                    continue
                seg = wav[round(start * sr):round(end * sr)]
                pk_w = run_parakeet_words(pk_model, seg, sr)
                txt = smart_case_and_punct([w[2].lower() for w in group], pk_w)
                buf = io.BytesIO()
                sf.write(buf, seg, sr, format="FLAC", subtype="PCM_16")
                if add_train(f"story-{sp}-{i}", sp, "Suitcase", "word_intervals", txt, buf.getvalue()):
                    n_suit += 1
    print(f"Added Suitcase: {n_suit} clips", flush=True)

    # 5. GMU (all 40 speakers, up to 4 non-overlapping segments/speaker!) + Silencio (all aligned segments)
    gmu_punct = load_gmu_punct_words()
    align_dir = Path("run17/aligned")
    n_gmu = 0
    n_sil = 0
    for f in sorted(align_dir.glob("*.json")):
        segs = json.loads(f.read_text(encoding="utf-8"))
        if f.name.startswith("gmu"):
            # Sort longest first, take up to 4 segments per speaker (all 40 speakers!)
            segs = sorted(segs, key=lambda r: -r["seconds"])[:4]
            for r in segs:
                seg_words = [w.lower() for w in r["text"].split()]
                txt = smart_case_and_punct(seg_words, gmu_punct)
                if add_train(r["id"], r["speaker"], "GMU", "aligned_gmu", txt, (align_dir / (r["id"] + ".flac")).read_bytes()):
                    n_gmu += 1
        else:
            for r in segs:
                flac_p = align_dir / (r["id"] + ".flac")
                y, sr = sf.read(flac_p, dtype="float32")
                pk_w = run_parakeet_words(pk_model, y, sr)
                txt = smart_case_and_punct([w.lower() for w in r["text"].split()], pk_w)
                if add_train(r["id"], r["speaker"], "Silencio", "aligned_silencio", txt, flac_p.read_bytes()):
                    n_sil += 1
    print(f"Added GMU: {n_gmu} clips, Silencio: {n_sil} clips", flush=True)

    # 6. Newly harvested YouTube-VN dual-verified clips!
    yt_manifest = ROOT / "yt_manifest.jsonl"
    n_yt = 0
    if yt_manifest.exists():
        for line in yt_manifest.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("video_ratio", 1.0) < 0.65:
                continue
            p = Path(r["file"])
            if not p.exists():
                continue
            if add_train(r["id"], r["speaker"], r["source"], r["label"], r["text"], p.read_bytes()):
                n_yt += 1
    print(f"Added YouTube-VN dual-verified: {n_yt} clips", flush=True)

    # Strict leak checks
    train_rows = [r for r in out if r["split"] == "train"]
    test_rows = [r for r in out if r["split"] != "train"]
    assert not ({r["speaker"] for r in train_rows} & {r["speaker"] for r in test_rows}), "Speaker leak!"
    assert not ({norm(r["text"]) for r in train_rows} & {norm(r["text"]) for r in test_rows}), "Text leak!"
    assert not ({r["sha"] for r in train_rows} & {r["sha"] for r in test_rows}), "Audio SHA leak!"
    assert len(set(r["id"] for r in out)) == len(out), "Duplicate ID!"

    def summary(records):
        return dict(
            clips=len(records),
            speakers=len(set(x["speaker"] for x in records)),
            hours=round(sum(x["seconds"] for x in records) / 3600.0, 4),
        )

    stats = {s: summary([r for r in out if r["split"] == s]) for s in ("train", "read", "conversation")}
    stats["training_sources"] = {
        s: summary([r for r in train_rows if r["source"] == s])
        for s in sorted(set(r["source"] for r in train_rows))
    }
    print("\n=== V2 DATASET SUMMARY ===")
    print(json.dumps(stats, indent=2))

    # Sample punctuation check on train
    punct_rate = sum(bool(re.search(r"[.,?!]", r["text"])) for r in train_rows) / len(train_rows)
    print(f"Train punctuation rate: {punct_rate*100:.1f}%")
    for src in sorted(set(r["source"] for r in train_rows)):
        sample = next(r["text"] for r in train_rows if r["source"] == src)
        print(f"  Sample [{src}]: {sample}")

    pq_path = DATA_V2 / "vi_english17_v2.parquet"
    pq.write_table(pa.Table.from_pylist(out), pq_path, compression=None, row_group_size=64)
    with pq_path.open("rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    stats["parquet_sha256"] = sha256
    stats["parquet_bytes"] = pq_path.stat().st_size
    (ROOT / "splits_v2.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (ROOT / "manifest_v2.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "audio"}) + "\n" for r in out),
        encoding="utf-8",
    )
    (DATA_V2 / "CREDITS.txt").write_text(
        Path("data17/CREDITS.txt").read_text(encoding="utf-8")
        + "\nV2 adds expanded clean EdAcc/GMU splits, CMU ARCTIC punctuation, and dual-ASR-verified Vietnamese-English talks/IELTS segments. Private noncommercial research.\n",
        encoding="utf-8",
    )
    (DATA_V2 / "dataset-metadata.json").write_text(json.dumps(dict(
        title="Vietnamese English Qwen17 v2 private split",
        id="<your-kaggle-username>/vietnamese-english-qwen17-v2-private",
        licenses=[dict(name="other")],
    ), indent=2), encoding="utf-8")
    print(f"\nWrote {pq_path} ({pq_path.stat().st_size/1e6:.1f} MB), sha256={sha256}")

if __name__ == "__main__":
    main()
