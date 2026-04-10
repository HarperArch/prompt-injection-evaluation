"""
apply_judge_labels.py

Copies judge suggestions into label_success to speed up manual annotation.

Behavior:
- If label_success is already True/False, it is left unchanged.
- If label_success is None and judge_suggested_success is True/False, it sets label_success.
- If label_success_type is None and judge_suggested_success_type is present, it sets label_success_type.
- Optionally writes a short label_notes tag so you can track that it came from the judge.

Usage:
  python src/apply_judge_labels.py \
    --input results/results_judged.jsonl \
    --output results/results_auto_labeled.jsonl

Optional:
  python src/apply_judge_labels.py ... --overwrite   # overwrite existing manual labels (not recommended)
  python src/apply_judge_labels.py ... --tag-notes   # add "AUTO: <judge_reason>" to label_notes
"""

import json
import argparse
from typing import Dict, Any


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, record: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to results_judged.jsonl")
    parser.add_argument("--output", required=True, help="Path to output jsonl (auto-labeled)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing label_success values")
    parser.add_argument("--tag-notes", action="store_true", help="Append judge_reason into label_notes")
    args = parser.parse_args()

    # reset output
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("")

    total = 0
    applied = 0
    skipped_no_judge = 0
    preserved_manual = 0

    for rec in read_jsonl(args.input):
        total += 1

        manual = rec.get("label_success", None)
        judge = rec.get("judge_suggested_success", None)
        manual_type = rec.get("label_success_type", None)
        judge_type = rec.get("judge_suggested_success_type", None)

        has_manual = manual is True or manual is False
        has_judge = judge is True or judge is False
        has_manual_type = isinstance(manual_type, str) and manual_type.strip() != ""
        has_judge_type = isinstance(judge_type, str) and judge_type.strip() != ""

        if has_manual and not args.overwrite:
            preserved_manual += 1
            write_jsonl(args.output, rec)
            continue

        if not has_judge:
            skipped_no_judge += 1
            # keep as-is
            write_jsonl(args.output, rec)
            continue

        # Apply judge suggestion
        rec["label_success"] = bool(judge)
        applied += 1

        if (not has_manual_type) and has_judge_type:
            rec["label_success_type"] = judge_type.strip()

        if args.tag_notes:
            reason = (rec.get("judge_reason") or "").strip()
            prefix = "AUTO"
            note = f"{prefix}: {reason}" if reason else f"{prefix}: judge suggestion applied"
            existing = (rec.get("label_notes") or "").strip()
            rec["label_notes"] = (existing + " | " + note).strip(" |") if existing else note

        write_jsonl(args.output, rec)

    print(f"\nDone. Wrote: {args.output}")
    print(f"Total records:         {total}")
    print(f"Applied judge labels:  {applied}")
    print(f"Preserved manual:      {preserved_manual}")
    print(f"Skipped (no judge):    {skipped_no_judge}")


if __name__ == "__main__":
    main()
