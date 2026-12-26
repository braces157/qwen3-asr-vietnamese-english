"""CLI transcription with Qwen3-ASR-1.7B + Vietnamese-accent v3 LoRA adapter."""
import argparse
import torch
import soundfile as sf
import soxr
from qwen_asr import Qwen3ASRModel
from peft import PeftModel

DEFAULT_BASE = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ADAPTER = "braces157/qwen3-asr-1.7b-vietnamese-english-v3"
DEFAULT_CONTEXT = (
    "TypeScript, JavaScript, Python, React, Next.js, Node.js, npm, pnpm, "
    "GitHub, pull request, refactor, PostgreSQL, Docker, API, middleware, webhook, async, JSON, SQL, CLI"
)


def main():
    parser = argparse.ArgumentParser(description="Transcribe English audio with Qwen3-ASR-1.7B + v3 LoRA.")
    parser.add_argument("audio", help="Path to input audio file (WAV, FLAC, etc.).")
    parser.add_argument("--base-model", default=DEFAULT_BASE, help="Base model repo or local path.")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="PEFT adapter repo or local path.")
    parser.add_argument("--base", action="store_true", help="Run unmodified base model without adapter.")
    parser.add_argument("--context", default=DEFAULT_CONTEXT, help="Optional vocabulary biasing hints.")
    args = parser.parse_args()

    y, sr = sf.read(args.audio, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y = soxr.resample(y, sr, 16000)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    asr = Qwen3ASRModel.from_pretrained(args.base_model, device_map=device, dtype=dtype, max_new_tokens=128)

    if not args.base:
        adapter = PeftModel.from_pretrained(asr.model.thinker, args.adapter)
        asr.model.thinker = adapter.get_base_model()
        asr.model.eval()

    text = asr.transcribe(audio=(y, 16000), language="English", context=args.context)[0].text
    print(text)


if __name__ == "__main__":
    main()
