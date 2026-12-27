"""Local desktop English dictation app using Qwen3-ASR-1.7B + Vietnamese & Non-Native v5 LoRA.

Loads weights from Hugging Face Hub on first run (or local paths via --base-model / --adapter).
No audio is saved unless you explicitly click 'Save example'.
"""
import argparse
import os
import queue
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import sounddevice as sd
import soundfile as sf
import soxr

DEFAULT_BASE = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ADAPTER = "braces157/qwen3-asr-1.7b-vietnamese-english-v5"
DEFAULT_CONTEXT = (
    "subagent, subagents, spin up a subagent, delegate, orchestrator, worktree, "
    "investigate the cause, root cause, reproduce, add a feature, refactor, wire up, "
    "smoke test, regression test, code review, open a PR, pull request, merge conflict, "
    "context window, system prompt, tool call, MCP server, handoff, "
    "parse, pass, file path, patch, cache, catch, build failed, loading state, "
    "edge case, race condition, stack trace, rollback, fallback, hotfix, "
    "TypeScript, JavaScript, Python, React, Next.js, Node.js, npm, pnpm, "
    "GitHub, PostgreSQL, Docker, API, middleware, webhook, async, localhost, JSON, SQL, CLI, endpoint"
)


class Recognizer:
    def __init__(self, base_model: str, adapter_repo: str):
        import torch
        from peft import PeftModel
        from qwen_asr import Qwen3ASRModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        if device == "cpu":
            torch.set_num_threads(min(6, os.cpu_count() or 1))

        self.device = device
        self.asr = Qwen3ASRModel.from_pretrained(
            base_model,
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa" if device == "cuda" else "eager",
            max_new_tokens=220,
        )
        self.adapter = PeftModel.from_pretrained(self.asr.model.thinker, adapter_repo)
        self.asr.model.thinker = self.adapter.get_base_model()
        self.asr.model.eval()

    def transcribe(self, audio: np.ndarray, use_adapter: bool, context: str) -> str:
        # Append 0.5s trailing silence to protect final consonants / last words
        padded = np.concatenate([np.asarray(audio, dtype=np.float32), np.zeros(8000, dtype=np.float32)])
        ctx = self.adapter.disable_adapter() if not use_adapter else nullcontext()
        with ctx:
            return self.asr.transcribe(audio=(padded, 16000), language=None, context=context)[0].text


def save_example(audio: np.ndarray | None, text: str, save_dir: Path) -> None:
    if not text.strip() or audio is None:
        raise ValueError("Record a clip and verify its transcript before saving.")
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = uuid.uuid4().hex
    sf.write(save_dir / f"{stem}.wav", audio, 16000, subtype="PCM_16")
    (save_dir / f"{stem}.txt").write_text(text.strip(), encoding="utf-8")


class DictationApp:
    def __init__(self, root: tk.Tk, base_model: str, adapter_repo: str, save_dir: Path):
        self.root = root
        self.save_dir = save_dir
        self.events: queue.Queue = queue.Queue()
        self.audio = None
        self.stream = None

        root.title("Qwen3-ASR 1.7B — Vietnamese-Accented English Dictation")
        root.minsize(580, 400)
        frame = ttk.Frame(root, padding=18)
        frame.pack(fill="both", expand=True)

        self.status = tk.StringVar(value="Loading Qwen3-ASR-1.7B + v5 LoRA adapter…")
        self.use_adapter = tk.BooleanVar(value=True)
        self.context = tk.StringVar(value=DEFAULT_CONTEXT)

        ttk.Label(frame, text="English Dictation (Qwen3-ASR 1.7B)", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        self.choice = ttk.Checkbutton(
            frame,
            text="Use Vietnamese & Non-Native v5 adapter (audio_tower + upper-LLM LoRA)",
            variable=self.use_adapter,
            state="disabled",
        )
        self.choice.pack(anchor="w", pady=6)

        ttk.Label(frame, text="Optional vocabulary hints (native Qwen3-ASR context biasing)").pack(anchor="w")
        ttk.Entry(frame, textvariable=self.context).pack(fill="x", pady=(3, 10))

        self.draft = tk.Text(frame, width=64, height=6, wrap="word", font=("Segoe UI", 12), padx=10, pady=8, undo=True)
        self.draft.pack(fill="both", expand=True)

        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=12)
        self.record = ttk.Button(bar, text="Record", command=self.toggle, state="disabled")
        self.record.pack(side="left")
        self.retry = ttk.Button(bar, text="Transcribe again", command=self.decode, state="disabled")
        self.retry.pack(side="left", padx=6)
        self.save = ttk.Button(bar, text="Save example", command=self.store, state="disabled")
        self.save.pack(side="left")
        ttk.Button(bar, text="Copy", command=self.copy).pack(side="right")

        ttk.Label(frame, textvariable=self.status, wraplength=540).pack(anchor="w")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.work(lambda: Recognizer(base_model, adapter_repo))
        root.after(100, self.poll)

    def work(self, fn):
        def task():
            try:
                self.events.put(fn())
            except Exception as err:
                self.events.put(err)
        threading.Thread(target=task, daemon=True).start()

    def poll(self):
        try:
            res = self.events.get_nowait()
            if isinstance(res, Exception):
                self.status.set(str(res))
                if hasattr(self, "engine"):
                    self.record.config(state="normal")
            elif isinstance(res, Recognizer):
                self.engine = res
                self.choice.config(state="normal")
                self.record.config(state="normal")
                self.status.set(f"Ready on {res.device.upper()}. Record up to 30s, then press Stop.")
            else:
                self.draft.delete("1.0", "end")
                self.draft.insert("1.0", res)
                self.status.set("Done. Toggle the adapter checkbox and click 'Transcribe again' to A/B test.")
                for btn in (self.record, self.retry, self.save):
                    btn.config(state="normal")
        except queue.Empty:
            pass

        if self.stream is not None:
            elapsed = time.monotonic() - self.start
            self.status.set(f"Recording   {elapsed:.1f} / 30 s")
            if elapsed >= 30:
                self.toggle()
        self.root.after(100, self.poll)

    def toggle(self):
        if self.stream is None:
            self.chunks = []
            try:
                self.rate = int(sd.query_devices(kind="input")["default_samplerate"])
                self.stream = sd.InputStream(
                    channels=1,
                    samplerate=self.rate,
                    dtype="float32",
                    callback=lambda data, *_: self.chunks.append(data[:, 0].copy()),
                )
                self.stream.start()
            except Exception as err:
                if self.stream is not None:
                    self.stream.close()
                self.stream = None
                self.status.set(str(err))
                return
            self.start = time.monotonic()
            self.record.config(text="Stop")
            for btn in (self.retry, self.save):
                btn.config(state="disabled")
        else:
            self.stream.stop()
            self.stream.close()
            self.stream = None
            self.record.config(text="Record")
            if not self.chunks or sum(map(len, self.chunks)) < self.rate * 0.4:
                self.status.set("Recording too short. Try again.")
                return
            self.audio = soxr.resample(np.concatenate(self.chunks), self.rate, 16000)
            self.decode()

    def decode(self):
        for btn in (self.record, self.retry, self.save):
            btn.config(state="disabled")
        self.status.set(f"Transcribing on {self.engine.device.upper()}…")
        use, hints = self.use_adapter.get(), self.context.get().strip()
        self.work(lambda: self.engine.transcribe(self.audio, use, hints))

    def copy(self):
        text = self.draft.get("1.0", "end").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status.set("Copied to clipboard.")

    def store(self):
        try:
            save_example(self.audio, self.draft.get("1.0", "end"), self.save_dir)
            self.status.set(f"Saved WAV + TXT pair in {self.save_dir}/")
            self.save.config(state="disabled")
        except Exception as err:
            messagebox.showerror("Could not save", str(err))

    def close(self):
        if self.stream is not None:
            self.stream.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Local desktop dictation app for Qwen3-ASR-1.7B v5.")
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    parser.add_argument("--save-dir", type=Path, default=Path("personal"))
    args = parser.parse_args()

    root = tk.Tk()
    DictationApp(root, args.base_model, args.adapter, args.save_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
