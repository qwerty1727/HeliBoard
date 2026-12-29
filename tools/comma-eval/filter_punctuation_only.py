#!/usr/bin/env python3
"""Extract punctuation-only pairs from the public SAGE Russian benchmark."""

import argparse
import csv
import json
import re
from pathlib import Path

PUNCTUATION_COMMA = re.compile(r"(?<!\d),(?!\d)")
WHITESPACE = re.compile(r"\s+")
WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*(?:[.,]\d+)?", re.UNICODE)


def without_punctuation_commas(text: str) -> str:
    """Remove sentence commas while preserving decimal commas such as 12,5."""
    return WHITESPACE.sub(" ", PUNCTUATION_COMMA.sub("", text.replace("\ufeff", ""))).strip()


def canonical(text: str) -> str:
    """Normalize only case, ё/е, whitespace and final sentence punctuation."""
    return without_punctuation_commas(text).rstrip(" .!?…").casefold().replace("ё", "е")


def is_single_sentence(text: str) -> bool:
    """The current rolling-window harness evaluates one sentence per record."""
    body = text.strip().rstrip(".!?… ")
    return not any(mark in body for mark in ".!?…\n")


def carry_terminal_mark(source: str, correction: str) -> str:
    """Keep the gold sentence-ending mark as user-typed context, not a model target."""
    mark = correction.rstrip()
    if mark and mark[-1] in ".!?…" and (not source.rstrip() or source.rstrip()[-1] not in ".!?…"):
        return source.rstrip() + mark[-1]
    return source


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="RUSpellRU/MultidomainGold JSONL files")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output TSV path")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of extracted rows")
    args = parser.parse_args()

    accepted = 0
    seen = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, delimiter="\t", lineterminator="\n")
        writer.writerow(("category", "input", "expected"))
        for path in args.inputs:
            for record in read_jsonl(path):
                seen += 1
                source = str(record.get("source", "")).strip()
                correction = str(record.get("correction", "")).strip()
                if not source or not correction:
                    continue
                if canonical(source) != canonical(correction):
                    continue
                if not is_single_sentence(source) or not is_single_sentence(correction):
                    continue
                if len(source) > 1000 or len(WORD.findall(source)) > 64:
                    continue
                category = str(record.get("domain") or path.parent.name)
                model_input = carry_terminal_mark(without_punctuation_commas(source), correction)
                writer.writerow((category, model_input, correction))
                accepted += 1
                if args.limit and accepted >= args.limit:
                    print(f"Read {seen} records; kept {accepted} punctuation-only pairs (limit reached).")
                    return

    print(f"Read {seen} records; kept {accepted} punctuation-only pairs.")


if __name__ == "__main__":
    main()
