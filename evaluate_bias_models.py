import json
import torch
import pandas as pd
from rouge_score import rouge_scorer

from models import BiasDetector, BiasMitigator  # uses your models/__init__.py

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print("\n🔎 Running evaluation on data/test.csv ...")

    # 1. Init models
    detector = BiasDetector(device=DEVICE)
    mitigator = BiasMitigator(device=DEVICE)

    # 2. Load test.csv
    df = pd.read_csv("data/test.csv")
    texts = df["text"].tolist()
    bias_types = df["bias_type"].tolist()

    # 3. ROUGE scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    # 4. Storage
    results = {
        "before_overall": [],
        "after_overall": [],
        "bias_types": [],
        "rouge": [],
        "samples": []  # full per-sample info for advanced plots
    }

    for text, btype in zip(texts, bias_types):
        # ---- BEFORE MITIGATION ----
        before_scores = detector.detect_all_biases(text)  # ✅ this exists in your BiasDetector
        before_overall = float(before_scores["overall"])

        # ---- MITIGATION ----
        summary = mitigator.generate_unbiased_summary(text, before_overall)

        # ---- AFTER MITIGATION ----
        after_scores = detector.detect_all_biases(summary)
        after_overall = float(after_scores["overall"])

        # ---- ROUGE ----
        try:
            r = scorer.score(text, summary)
            rouge_1 = float(r["rouge1"].fmeasure)
            rouge_2 = float(r["rouge2"].fmeasure)
            rouge_L = float(r["rougeL"].fmeasure)
        except Exception as e:
            print(f"⚠️ ROUGE error on one sample: {e}")
            rouge_1 = rouge_2 = rouge_L = 0.0

        # ---- Save aggregates ----
        results["before_overall"].append(before_overall)
        results["after_overall"].append(after_overall)
        results["bias_types"].append(btype)
        results["rouge"].append(
            {"rouge1": rouge_1, "rouge2": rouge_2, "rougeL": rouge_L}
        )

        # ---- Save full sample ----
        results["samples"].append(
            {
                "original_text": text,
                "mitigated_text": summary,
                "bias_type": btype,
                "before_scores": before_scores,
                "after_scores": after_scores,
                "rouge": {
                    "rouge1": rouge_1,
                    "rouge2": rouge_2,
                    "rougeL": rouge_L,
                },
            }
        )

    # 5. Dump JSON
    with open("bias_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n✅ Saved: bias_evaluation_results.json")


if __name__ == "__main__":
    main()
