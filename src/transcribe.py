"""CLI transcription with Qwen3-ASR-1.7B + Vietnamese & Non-Native English v6 LoRA adapter."""
import argparse
import numpy as np
import soundfile as sf
import soxr
import torch
from peft import PeftModel
from qwen_asr import Qwen3ASRModel

DEFAULT_BASE = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ADAPTER = "braces157/qwen3-asr-1.7b-vietnamese-english-v6"
DEFAULT_CONTEXT = (
    "T3 Code, Echo, subagent, subagents, spin up a subagent, delegate, orchestrator, worktree, "
    "handoff, context window, system prompt, tool call, MCP server, slash command, "
    "investigate the cause, root cause, reproduce, add a feature, refactor, wire up, "
    "smoke test, regression test, code review, open a PR, pull request, merge conflict, "
    "rebase, branch, sidebar, thread, parse, pass, file path, patch, cache, catch, "
    "build failed, loading state, edge case, race condition, stack trace, rollback, fallback, hotfix, "
    "TypeScript, JavaScript, Python, React, Next.js, Node.js, npm, pnpm, "
    "GitHub, PostgreSQL, Docker, API, middleware, webhook, async, localhost, JSON, SQL, CLI, endpoint"
)


def main():
    parser = argparse.ArgumentParser(description="Transcribe English audio with Qwen3-ASR-1.7B + v6 LoRA.")
    parser.add_argument("audio", help="Path to input audio file (WAV, FLAC, etc.).")
    parser.add_argument("--base-model", default=DEFAULT_BASE, help="Base model repo or local path.")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="PEFT adapter repo or local path.")
    parser.add_argument("--base", action="store_true", help="Run unmodified base model without adapter.")
    parser.add_argument("--context", default=DEFAULT_CONTEXT, help="Optional vocabulary biasing hints.")
    parser.add_argument("--language", default=None, help="Language override (default: auto / None).")
    parser.add_argument("--tail-pad", type=float, default=0.5, help="Trailing silence seconds to protect final words.")
    args = parser.parse_args()

    y, sr = sf.read(args.audio, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y = soxr.resample(y, sr, 16000)
    if args.tail_pad > 0:
        y = np.concatenate([y, np.zeros(int(round(args.tail_pad * 16000)), dtype=np.float32)])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    asr = Qwen3ASRModel.from_pretrained(
        args.base_model,
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa" if device == "cuda" else "eager",
        max_new_tokens=220,
    )

    if not args.base:
        adapter = PeftModel.from_pretrained(asr.model.thinker, args.adapter)
        asr.model.thinker = adapter.get_base_model()
        asr.model.eval()

    text = asr.transcribe(audio=(y, 16000), language=args.language, context=args.context)[0].text
    print(text)


if __name__ == "__main__":
    main()
