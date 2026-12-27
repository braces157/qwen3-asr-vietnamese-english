"""Fast keyboard-first audio review & transcript correction tool for v5 eval/hard-accent clips (#2, #6, #7).

Shortcuts:
  Space       Play / replay clip at 1.0x
  Ctrl+S      Play clip at 0.8x (slower)
  1 / 2 / 3   Copy Whisper / Base Qwen / YouTube VTT into the editor (when focus is outside editor, or click button)
  Ctrl+Enter  Save transcript & advance to next clip
  Ctrl+D      Drop clip (cut mid-word / unintelligible / non-Vietnamese) & advance
  Ctrl+Right  Skip without saving
"""
import io, json, threading, tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
V5_DIR = ROOT / "run17_v5"
V5_DIR.mkdir(parents=True, exist_ok=True)
QUEUE_PATH = V5_DIR / "review_queue.jsonl"
OUT_PATH = V5_DIR / "human_verified_refs.json"


def build_default_queue():
    """Build review queue from v4 parquet + Stage 1 teacher outputs:
    - test_coding (ONLY VNTECH-TrungVo & VNTECH-FPT-CAIO; drops VNTECH-PolyglotSWE per #2)
    - val (all non-GMU val clips)
    - failed low-band IELTS clips from train that dropped on Whisper/VTT agreement (#6)
    """
    parquet_p = ROOT / "data17_v4" / "vi_english17_v4_raw.parquet"
    w_p = ROOT / "results17_v4" / "teacher_whisper.json"
    q_p = ROOT / "results17_v4" / "teacher_base_qwen.json"
    w_map = json.loads(w_p.read_text(encoding="utf-8")) if w_p.exists() else {}
    q_map = json.loads(q_p.read_text(encoding="utf-8")) if q_p.exists() else {}

    # Also load exact kept v4 val & test_coding texts from base_* jsons
    v4_kept = {}
    for fn in ("base_test_coding_forced.json", "base_val_forced.json"):
        p = ROOT / "results17_v4" / fn
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8")):
                v4_kept[r["id"]] = r["reference"]

    audio_dir = V5_DIR / "review_audio"
    audio_dir.mkdir(exist_ok=True)
    queue = []
    # Priority 1: test_coding (excluding VNTECH-PolyglotSWE), Priority 2: val (YT/IELTS/Tech)
    for target_split in ("test_coding", "val"):
        for batch in pq.ParquetFile(parquet_p).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if r["split"] != target_split:
                    continue
                if r["speaker"] == "VNTECH-PolyglotSWE":
                    continue  # Dropped per audit #2 (podcast host Charlie, 2% base WER)
                if r["source"] == "GMU":
                    continue  # Human-verified Stella passage
                if r["id"] not in v4_kept:
                    continue
                ap = audio_dir / f"{r['id']}.flac"
                if not ap.exists():
                    ap.write_bytes(r["audio"])
                queue.append(dict(
                    id=r["id"],
                    split=target_split,
                    speaker=r["speaker"],
                    source=r["source"],
                    seconds=round(float(r["seconds"]), 2),
                    audio_path=str(ap),
                    v4_label=v4_kept[r["id"]],
                    whisper=w_map.get(r["id"], ""),
                    base_qwen=q_map.get(r["id"], ""),
                    vtt=r["text"],
                ))
    QUEUE_PATH.write_text("".join(json.dumps(x) + "\n" for x in queue), encoding="utf-8")
    return queue


class ReviewApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        if not QUEUE_PATH.exists():
            self.items = build_default_queue()
        else:
            self.items = [json.loads(s) for s in QUEUE_PATH.read_text(encoding="utf-8").splitlines() if s.strip()]
        self.saved = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}

        # Start at first unreviewed item
        self.idx = 0
        for i, it in enumerate(self.items):
            if it["id"] not in self.saved:
                self.idx = i
                break

        root.title("v5 Audio Transcript Reviewer — Vietnamese-Accented English")
        root.geometry("920x660")
        main = ttk.Frame(root, padding=14)
        main.pack(fill="both", expand=True)

        self.header_var = tk.StringVar()
        ttk.Label(main, textvariable=self.header_var, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(
            main,
            text="Rule (#7): Write standard word endings (build/bugs/case), keep speaker's actual words & order. Ctrl+Enter=Save & Next | Space=Play | Ctrl+S=0.8x | Ctrl+D=Drop",
            foreground="#444",
        ).pack(anchor="w", pady=(2, 8))

        # Audio controls
        ctrl = ttk.Frame(main)
        ctrl.pack(fill="x", pady=(0, 8))
        ttk.Button(ctrl, text="Play 1.0x (Space)", command=lambda: self.play(1.0)).pack(side="left")
        ttk.Button(ctrl, text="Play 0.8x (Ctrl+S)", command=lambda: self.play(0.8)).pack(side="left", padx=6)
        ttk.Button(ctrl, text="Stop", command=sd.stop).pack(side="left")
        self.filter_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Jump to unreviewed only", variable=self.filter_var).pack(side="right")

        # 3 reference candidates side-by-side vertically with 1-click copy buttons
        self.cand_vars = {}
        for key, label in (("whisper", "Whisper (v4)"), ("base_qwen", "Base Qwen"), ("vtt", "YouTube VTT")):
            row = ttk.Frame(main)
            row.pack(fill="x", pady=3)
            ttk.Button(row, text=f"Use {label}", width=16, command=lambda k=key: self.use_cand(k)).pack(side="left", anchor="n")
            v = tk.StringVar()
            self.cand_vars[key] = v
            ttk.Label(row, textvariable=v, wraplength=720, justify="left", relief="groove", padding=6).pack(side="left", fill="x", expand=True, padx=(8, 0))

        ttk.Label(main, text="Verified transcript (edit here):", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 2))
        self.editor = tk.Text(main, height=5, wrap="word", font=("Segoe UI", 12), padx=8, pady=8, undo=True)
        self.editor.pack(fill="both", expand=True)

        bar = ttk.Frame(main)
        bar.pack(fill="x", pady=(10, 0))
        ttk.Button(bar, text="< Prev", command=self.prev_item).pack(side="left")
        ttk.Button(bar, text="Skip >", command=self.next_item).pack(side="left", padx=6)
        ttk.Button(bar, text="Drop Clip (Ctrl+D)", command=self.drop_current).pack(side="left", padx=12)
        ttk.Button(bar, text="Save & Next (Ctrl+Enter)", command=self.save_and_next).pack(side="right")

        self.status_var = tk.StringVar()
        ttk.Label(main, textvariable=self.status_var, foreground="#0a5").pack(anchor="w", pady=(6, 0))

        root.bind("<Control-Return>", lambda e: (self.save_and_next(), "break")[1])
        root.bind("<Control-s>", lambda e: (self.play(0.8), "break")[1])
        root.bind("<Control-d>", lambda e: (self.drop_current(), "break")[1])
        root.bind("<Control-Right>", lambda e: (self.next_item(), "break")[1])
        root.bind("<Control-Left>", lambda e: (self.prev_item(), "break")[1])
        root.bind("<F5>", lambda e: self.play(1.0))
        root.bind("<space>", self._on_space)

        self.load_item()

    def _on_space(self, event):
        if event.widget is self.editor:
            return
        self.play(1.0)
        return "break"

    def current(self):
        return self.items[self.idx]

    def load_item(self):
        sd.stop()
        it = self.current()
        done_n = len(self.saved)
        tot_n = len(self.items)
        state = self.saved.get(it["id"], {}).get("status", "UNREVIEWED")
        self.header_var.set(
            f"[{self.idx + 1}/{tot_n}] ({done_n} reviewed)  |  split={it['split']}  |  {it['speaker']} ({it['source']}, {it['seconds']}s)  |  {state}"
        )
        self.cand_vars["whisper"].set(it.get("whisper") or it.get("v4_label", ""))
        self.cand_vars["base_qwen"].set(it.get("base_qwen", ""))
        self.cand_vars["vtt"].set(it.get("vtt", ""))

        existing = self.saved.get(it["id"], {}).get("text")
        txt = existing if existing is not None else it.get("v4_label", "")
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", txt)
        self.play(1.0)

    def use_cand(self, key):
        txt = self.cand_vars[key].get().strip()
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", txt)

    def play(self, speed: float = 1.0):
        sd.stop()
        p = self.current()["audio_path"]
        def _worker():
            y, sr = sf.read(p, dtype="float32")
            sd.play(y, int(sr * speed))
        threading.Thread(target=_worker, daemon=True).start()

    def _persist(self):
        OUT_PATH.write_text(json.dumps(self.saved, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_and_next(self):
        it = self.current()
        txt = " ".join(self.editor.get("1.0", "end").split())
        if not txt:
            messagebox.showwarning("Empty", "Transcript is empty. Use Drop Clip if unusable.")
            return
        self.saved[it["id"]] = dict(status="verified", split=it["split"], speaker=it["speaker"], text=txt)
        self._persist()
        self.status_var.set(f"Saved {it['id']} ({len(self.saved)}/{len(self.items)} done)")
        self.next_item()

    def drop_current(self):
        it = self.current()
        self.saved[it["id"]] = dict(status="dropped", split=it["split"], speaker=it["speaker"], text="")
        self._persist()
        self.status_var.set(f"Dropped {it['id']} ({len(self.saved)}/{len(self.items)} done)")
        self.next_item()

    def next_item(self):
        if self.filter_var.get():
            for j in range(self.idx + 1, len(self.items)):
                if self.items[j]["id"] not in self.saved:
                    self.idx = j
                    self.load_item()
                    return
        if self.idx + 1 < len(self.items):
            self.idx += 1
            self.load_item()
        else:
            messagebox.showinfo("Done", f"Reached end of queue! Reviewed {len(self.saved)}/{len(self.items)} clips.")

    def prev_item(self):
        if self.idx > 0:
            self.idx -= 1
            self.load_item()


if __name__ == "__main__":
    if "--build-only" in __import__("sys").argv:
        q = build_default_queue()
        print(f"Built review queue: {len(q)} clips ({sum(x['seconds'] for x in q)/60:.1f} min) -> {QUEUE_PATH}")
    else:
        root = tk.Tk()
        ReviewApp(root)
        root.mainloop()
