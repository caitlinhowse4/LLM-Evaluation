import json
from pathlib import Path

import pandas as pd
import evaluate
from bert_score import score as bertscore

DATA_PATH = Path("data/summaries.jsonl")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

rouge = evaluate.load("rouge")


def load_jsonl(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def compute_bertscore(cands, refs):
    # Returns F1 scores per item
    P, R, F1 = bertscore(cands, refs, lang="en", rescale_with_baseline=True)
    return [float(x) for x in F1]


def main():
    items = load_jsonl(DATA_PATH)
    if not items:
        raise ValueError("No items found in data/summaries.jsonl")

    rows = []
    for it in items:
        ref = it["baseline_summary"]
        a = it["model_a_summary"]
        b = it["model_b_summary"]

        # ROUGE for each model vs reference
        rouge_a = rouge.compute(predictions=[a], references=[ref], use_aggregator=False)
        rouge_b = rouge.compute(predictions=[b], references=[ref], use_aggregator=False)

        rows.append({
            "doc_id": it["doc_id"],
            "model_a_name": it["model_a_name"],
            "model_b_name": it["model_b_name"],
            "rougeL_a": float(rouge_a["rougeL"][0]),
            "rougeL_b": float(rouge_b["rougeL"][0])
        })

    df = pd.DataFrame(rows)

    # BERTScore across all docs (more efficient in batch)
    bert_a = compute_bertscore(
        cands=[it["model_a_summary"] for it in items],
        refs=[it["baseline_summary"] for it in items],
    )
    bert_b = compute_bertscore(
        cands=[it["model_b_summary"] for it in items],
        refs=[it["baseline_summary"] for it in items],
    )
    df["bertscore_f1_a"] = bert_a
    df["bertscore_f1_b"] = bert_b

    # Simple combined score (you can tune weights)
    df["overall_a"] = 0.5 * df["rougeL_a"] + 0.5 * df["bertscore_f1_a"]
    df["overall_b"] = 0.5 * df["rougeL_b"] + 0.5 * df["bertscore_f1_b"]

    df["winner"] = df.apply(
        lambda r: "A" if r["overall_a"] > r["overall_b"]
        else "B" if r["overall_b"] > r["overall_a"]
        else "Tie",
        axis=1
    )

    out_csv = OUTPUT_DIR / "per_document_scores_free.csv"
    df.to_csv(out_csv, index=False)

    report = {
        "model_a": df["model_a_name"].iloc[0],
        "model_b": df["model_b_name"].iloc[0],
        "docs": int(len(df)),
        "avg_overall_a": float(df["overall_a"].mean()),
        "avg_overall_b": float(df["overall_b"].mean()),
        "a_wins": int((df["winner"] == "A").sum()),
        "b_wins": int((df["winner"] == "B").sum()),
        "ties": int((df["winner"] == "Tie").sum()),
        "overall_winner": "A" if df["overall_a"].mean() > df["overall_b"].mean()
                          else "B" if df["overall_b"].mean() > df["overall_a"].mean()
                          else "Tie"
    }

    with (OUTPUT_DIR / "summary_report_free.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved:", out_csv)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()