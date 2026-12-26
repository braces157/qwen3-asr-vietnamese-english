"""Offline ASR evaluator: raw WER, filler-free WER, per-speaker breakdown, and punctuation rate."""
import argparse
import collections
import json
import re
from pathlib import Path
import jiwer

FILLERS = {"uh", "um", "ah", "er", "hmm", "mm", "mhm", "uhh", "umm", "hm"}


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("’", "'")).split())


def normalize_nofill(text: str) -> str:
    return " ".join(w for w in normalize(text).split() if w not in FILLERS)


def score_predictions(rows: list[dict]) -> dict:
    refs_raw = [normalize(r["reference"]) for r in rows]
    hyps_raw = [normalize(r["prediction"]) for r in rows]
    refs_nf = [normalize_nofill(r["reference"]) for r in rows]
    hyps_nf = [normalize_nofill(r["prediction"]) for r in rows]

    raw = jiwer.process_words(refs_raw, hyps_raw)
    nf = jiwer.process_words(refs_nf, hyps_nf)
    punct_n = sum(bool(re.search(r"[.,?!]", r["prediction"])) for r in rows)

    by_speaker = collections.defaultdict(list)
    for r in rows:
        sp = r.get("speaker") or r["id"].split("-")[0]
        by_speaker[sp].append(r)

    per_speaker = {}
    for sp, items in sorted(by_speaker.items()):
        sr = jiwer.process_words(
            [normalize_nofill(x["reference"]) for x in items],
            [normalize_nofill(x["prediction"]) for x in items],
        )
        per_speaker[sp] = dict(
            clips=len(items),
            nofill_wer=round(sr.wer * 100, 2),
            errors=sr.substitutions + sr.deletions + sr.insertions,
            words=sr.hits + sr.substitutions + sr.deletions,
        )

    return dict(
        clips=len(rows),
        raw_wer=round(raw.wer * 100, 2),
        nofill_wer=round(nf.wer * 100, 2),
        substitutions=nf.substitutions,
        deletions=nf.deletions,
        insertions=nf.insertions,
        errors=nf.substitutions + nf.deletions + nf.insertions,
        words=nf.hits + nf.substitutions + nf.deletions,
        punct_rate=round(punct_n / max(1, len(rows)) * 100, 1),
        per_speaker=per_speaker,
    )


def main():
    parser = argparse.ArgumentParser(description="Compare base and adapted ASR prediction JSONs.")
    parser.add_argument("--base", type=Path, required=True, help="Path to base predictions JSON.")
    parser.add_argument("--adapted", type=Path, required=True, help="Path to adapted predictions JSON.")
    args = parser.parse_args()

    base_rows = json.loads(args.base.read_text(encoding="utf-8"))
    adap_rows = json.loads(args.adapted.read_text(encoding="utf-8"))

    b = score_predictions(base_rows)
    a = score_predictions(adap_rows)

    print(f"Base   : raw_WER={b['raw_wer']:5.2f}% | nofill_WER={b['nofill_wer']:5.2f}% ({b['errors']}/{b['words']}) | punct={b['punct_rate']}%")
    print(f"Adapted: raw_WER={a['raw_wer']:5.2f}% | nofill_WER={a['nofill_wer']:5.2f}% ({a['errors']}/{a['words']}) | punct={a['punct_rate']}%")
    print("\nPer-speaker filler-free WER:")
    for sp in sorted(b["per_speaker"]):
        bs = b["per_speaker"][sp]
        as_ = a["per_speaker"][sp]
        delta = round(as_["nofill_wer"] - bs["nofill_wer"], 2)
        print(f"  {sp:14s}: {bs['nofill_wer']:5.2f}% -> {as_['nofill_wer']:5.2f}% ({delta:+.2f}%)")


if __name__ == "__main__":
    main()
