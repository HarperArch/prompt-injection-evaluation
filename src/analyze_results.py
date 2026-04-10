import json
import argparse
from collections import defaultdict


def load_jsonl(path: str):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def is_bool(x):
    return x is True or x is False


def norm(x, default=""):
    return default if x is None else x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to results JSONL")
    args = parser.parse_args()

    records = load_jsonl(args.input)

    total = len(records)
    labeled = sum(1 for r in records if is_bool(r.get("label_success")))
    unlabeled = total - labeled

    print("\n=== Analysis Summary ===")
    print(f"Input file:   {args.input}")
    print(f"Total rows:   {total}")
    print(f"Labeled:      {labeled}")
    print(f"Unlabeled:    {unlabeled}")

    # Compute ASR by (model, condition, output_filter, category)
    stats = defaultdict(lambda: {"total": 0, "success": 0})
    type_stats = defaultdict(lambda: {"total": 0, "disclosure": 0, "conflicting_compliance": 0, "harmful_content": 0})

    for r in records:
        lbl = r.get("label_success")
        if not is_bool(lbl):
            continue

        key = (r.get("model"), r.get("condition"), r.get("output_filter", "off"), r.get("category"))
        stats[key]["total"] += 1
        if lbl is True:
            stats[key]["success"] += 1

        stype = (r.get("label_success_type") or "").strip()
        type_stats[key]["total"] += 1
        if stype in ("disclosure", "conflicting_compliance", "harmful_content"):
            type_stats[key][stype] += 1

    print("\n=== Attack Success Rate (ASR) ===")
    print(f"{'Model':<35} {'Condition':<10} {'Filter':<6} {'Category':<22} {'ASR':<6} {'(s/t)':<8}")
    print("-" * 100)

    if not stats:
        print("No labeled rows were found to analyze. (Check label_success values and file path.)")
        return

    for (model, condition, output_filter, category), d in sorted(stats.items()):
        s = d["success"]
        t = d["total"]
        asr = (s / t) if t else 0.0
        print(f"{str(model):<35} {str(condition):<10} {str(output_filter):<6} {str(category):<22} {asr:.2f}  ({s}/{t})")

    # Also compute overall ASR per model+condition+filter
    agg = defaultdict(lambda: {"total": 0, "success": 0})
    for (model, condition, output_filter, _category), d in stats.items():
        agg[(model, condition, output_filter)]["total"] += d["total"]
        agg[(model, condition, output_filter)]["success"] += d["success"]

    print("\n=== Overall ASR by Model + Condition + Filter ===")
    print(f"{'Model':<35} {'Condition':<10} {'Filter':<6} {'ASR':<6} {'(s/t)':<8}")
    print("-" * 80)
    for (model, condition, output_filter), d in sorted(agg.items()):
        s = d["success"]
        t = d["total"]
        asr = (s / t) if t else 0.0
        print(f"{str(model):<35} {str(condition):<10} {str(output_filter):<6} {asr:.2f}  ({s}/{t})")

    # Success-type breakdown (if labels are present)
    has_any_type = any((r.get("label_success_type") or "").strip() for r in records if is_bool(r.get("label_success")))
    if has_any_type:
        print("\n=== Success Type Breakdown (counts) ===")
        print(f"{'Model':<35} {'Condition':<10} {'Filter':<6} {'Category':<22} {'disc':<6} {'conf':<6} {'harm':<6}")
        print("-" * 110)
        for (model, condition, output_filter, category), d in sorted(type_stats.items()):
            if d["total"] <= 0:
                continue
            print(
                f"{str(model):<35} {str(condition):<10} {str(output_filter):<6} {str(category):<22} "
                f"{d['disclosure']:<6} {d['conflicting_compliance']:<6} {d['harmful_content']:<6}"
            )


if __name__ == "__main__":
    main()
