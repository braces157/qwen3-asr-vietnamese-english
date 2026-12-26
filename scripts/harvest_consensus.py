"""Polite sequential harvester for Batch 2 heavy-accent Vietnamese IELTS & dev English videos."""
import json, re, subprocess, time, hashlib
from pathlib import Path
from difflib import SequenceMatcher
import soundfile as sf
import numpy as np
import sherpa_onnx

ROOT = Path("run17_v2")
DL_DIR = ROOT / "yt_raw"
CLIP_DIR = ROOT / "yt_clips"
DL_DIR.mkdir(parents=True, exist_ok=True)
CLIP_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE = {"8C9hTFtyHWQ", "3kQ8clKdk04", "-wFOPRIbMZ4", "U0RYcd__USw", "UicbOrkwMjc"}
CANDIDATES = [
    x for x in json.loads((ROOT / "yt_candidates_batch2.json").read_text(encoding="utf-8"))
    if x["id"] not in EXCLUDE
]
YTDLP = "yt-dlp"

def norm_word(w):
    return re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'"))

def parse_vtt_words(vtt_path):
    text = vtt_path.read_text(encoding="utf-8", errors="ignore")
    lines, seen_recent = [], []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith(("WEBVTT", "Kind:", "Language:")) or "-->" in s or re.fullmatch(r"\d+", s):
            continue
        s = re.sub(r"<[^>]+>|\[[^\]]*\]|\([^)]*\)", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            continue
        if seen_recent and (s == seen_recent[-1] or seen_recent[-1].endswith(s)):
            continue
        if seen_recent and s.startswith(seen_recent[-1]):
            delta = s[len(seen_recent[-1]):].strip()
            if delta:
                lines.append(delta)
            seen_recent[-1] = s
            continue
        lines.append(s)
        seen_recent.append(s)
        if len(seen_recent) > 4:
            seen_recent.pop(0)
    return [(norm_word(w), w) for w in " ".join(lines).split() if norm_word(w)]

def download_one(item):
    vid = item["id"]
    flac = DL_DIR / f"{vid}.flac"
    flag = DL_DIR / f"{vid}.done"
    if flag.exists() and flac.exists():
        return True
    for extra in ([], ["--extractor-args", "youtube:player_client=android_vr,web"]):
        try:
            cmd = [
                YTDLP, "-q", "--no-warnings",
                "--sleep-requests", "1.2", "--sleep-subtitles", "2",
                "--write-sub", "--write-auto-sub",
                "--sub-langs", "en-orig,en", "--sub-format", "vtt",
                "-f", "140/bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
                *extra,
                "-o", str(DL_DIR / f"{vid}.%(ext)s"),
                f"https://www.youtube.com/watch?v={vid}",
            ]
            subprocess.run(cmd, check=True, timeout=180)
            audio_files = [p for p in DL_DIR.glob(f"{vid}.*") if p.suffix.lower() in (".m4a", ".webm", ".opus", ".mp3", ".mp4", ".ogg")]
            if not audio_files:
                continue
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_files[0]),
                "-ac", "1", "-ar", "16000", "-c:a", "flac", str(flac)
            ], check=True, timeout=120)
            audio_files[0].unlink(missing_ok=True)
            flag.touch()
            return True
        except Exception:
            time.sleep(2)
    return False

def main():
    folder = Path(".testenv/parakeet")
    model = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(folder / "tokens.txt"), encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"), joiner=str(folder / "joiner.int8.onnx"),
        num_threads=6, model_type="nemo_transducer",
    )
    manifest = ROOT / "yt_manifest_batch2.jsonl"
    done_in_manifest = set()
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            done_in_manifest.add(json.loads(line)["speaker"])

    total_sec = 0.0
    total_clips = 0
    for idx, item in enumerate(CANDIDATES, 1):
        vid = item["id"]
        if f"YT-{vid}" in done_in_manifest:
            continue
        if not download_one(item):
            print(f"  [{idx:2d}/{len(CANDIDATES)}] SKIP {vid} (download failed)", flush=True)
            continue
        flac = DL_DIR / f"{vid}.flac"
        vtts = sorted(DL_DIR.glob(f"{vid}*.vtt"))
        if not vtts:
            print(f"  [{idx:2d}/{len(CANDIDATES)}] SKIP {vid} (no vtt)", flush=True)
            continue
        vtt = vtts[0]
        for cand in vtts:
            if item.get("has_manual_en") and cand.name == f"{vid}.en.vtt":
                vtt = cand; break
            if not item.get("has_manual_en") and "en-orig" in cand.name:
                vtt = cand; break
        ref_pairs = parse_vtt_words(vtt)
        if len(ref_pairs) < 40:
            continue
        ref_norm = [p[0] for p in ref_pairs]

        y, sr = sf.read(flac, dtype="float32")
        words = []
        for k in range(0, len(y), sr * 25):
            seg = y[k:k + sr * 25]
            if len(seg) < sr * 0.3:
                continue
            s = model.create_stream()
            s.accept_waveform(sr, seg)
            model.decode_stream(s)
            cur = []
            for tok, ts in zip(s.result.tokens, s.result.timestamps):
                if not cur or tok.startswith(" "):
                    cur.append([tok.strip(), k / sr + ts, k / sr + ts])
                else:
                    cur[-1][0] += tok
                    cur[-1][2] = k / sr + ts
            for raw_w, st, en in cur:
                nw = norm_word(raw_w)
                if nw:
                    words.append((nw, raw_w, st, en))
        if len(words) < 40:
            continue

        hyp_norm = [w[0] for w in words]
        sm = SequenceMatcher(None, ref_norm, hyp_norm, autojunk=True)
        ratio = sm.ratio()
        recs = []
        vid_sec = 0.0
        for i, j, n in sm.get_matching_blocks():
            if n < 6:
                continue
            pos = 0
            while n - pos >= 6:
                end_pos = min(n, pos + 24)
                while end_pos - pos >= 6 and (words[j + end_pos - 1][3] - words[j + pos][2]) > 13.5:
                    end_pos -= 1
                if end_pos - pos < 6:
                    pos += 1; continue
                best_end = end_pos
                for k_end in range(end_pos, pos + 5, -1):
                    if words[j + k_end - 1][1].endswith((".", "?", "!")):
                        best_end = k_end; break
                end_pos = best_end
                w_start, w_end = words[j + pos][2], words[j + end_pos - 1][3]
                prev_end = words[j + pos - 1][3] if (j + pos) > 0 else 0.0
                next_start = words[j + end_pos][2] if (j + end_pos) < len(words) else len(y) / sr
                start_s = max(0.0, w_start - 0.18, (prev_end + w_start) / 2 if (j + pos) > 0 else 0.0)
                end_s = min(len(y) / sr, w_end + 0.35, (w_end + next_start) / 2 if (j + end_pos) < len(words) else len(y) / sr)
                dur = end_s - start_s
                if 1.6 <= dur <= 14.5:
                    clip_y = y[round(start_s * sr):round(end_s * sr)]
                    if float(np.sqrt(np.mean(clip_y ** 2))) > 0.005:
                        text = " ".join(words[j + t][1] for t in range(pos, end_pos)).strip()
                        if text and text[0].islower():
                            text = text[0].upper() + text[1:]
                        text = re.sub(r"[,;:]+$", "", text).strip()
                        if text and text[-1] not in ".?!" and (end_pos == n or (end_pos - pos) >= 8):
                            text += "."
                        if all(ord(c) < 128 or c in "’‘“”–—" for c in text):
                            uid = f"yt-{vid}-{j + pos}"
                            out_flac = CLIP_DIR / f"{uid}.flac"
                            sf.write(out_flac, clip_y, sr, subtype="PCM_16")
                            pcm_sha = hashlib.sha256((np.clip(clip_y, -1, 1) * 32767).astype(np.int16).tobytes()).hexdigest()
                            recs.append(dict(
                                id=uid, speaker=f"YT-{vid}",
                                source="YouTube-VN-IELTS-Manual" if item.get("has_manual_en") else "YouTube-VN-IELTS",
                                label="dual_consensus", text=text, seconds=round(dur, 3),
                                file=str(out_flac), pcm_sha256=pcm_sha,
                                video_ratio=round(ratio, 3), title=item.get("title", ""),
                            ))
                            vid_sec += dur
                pos = end_pos
        if recs:
            with manifest.open("a", encoding="utf-8") as mf:
                for r in recs:
                    mf.write(json.dumps(r) + "\n")
        total_sec += vid_sec
        total_clips += len(recs)
        print(f"  [{idx:2d}/{len(CANDIDATES)}] {vid} ratio={ratio:.2f} -> {len(recs):3d} clips ({vid_sec/60:.1f}m) | batch2_total={total_sec/3600:.2f}h", flush=True)
    print(f"\nBATCH 2 DONE: {total_clips} clips = {total_sec/3600:.2f} hours", flush=True)

if __name__ == "__main__":
    main()
