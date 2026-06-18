import argparse
import csv
from collections import defaultdict

import main
from train import combine_label


DEFAULT_EVALUATION_DATA_PATH = "evaluation_data.csv"


def load_evaluation_data(csv_path):
    with open(csv_path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != ["text", "expected_type", "expected_category"]:
            raise ValueError("evaluation_data.csv 欄位必須固定為：text,expected_type,expected_category")

        rows = []
        for row in reader:
            text = row["text"].strip()
            expected_type = row["expected_type"].strip()
            expected_category = row["expected_category"].strip()

            if not text or not expected_type or not expected_category:
                continue

            rows.append({
                "text": text,
                "expected_type": expected_type,
                "expected_category": expected_category,
            })

    if not rows:
        raise ValueError("evaluation_data.csv 至少需要一筆驗收資料")

    return rows


def predict_cases(cases):
    return [
        main.predict_transaction(main.PredictRequest(text=case["text"]))
        for case in cases
    ]


def summarize_results(cases, predictions):
    total = len(cases)
    correct = 0
    errors = []
    low_confidence = []
    by_category = defaultdict(lambda: {"total": 0, "correct": 0})

    for case, prediction in zip(cases, predictions):
        expected_label = combine_label(case["expected_type"], case["expected_category"])
        predicted_label = prediction.get("label") or combine_label(prediction["type"], prediction["category"])
        matched = expected_label == predicted_label

        by_category[expected_label]["total"] += 1

        if matched:
            correct += 1
            by_category[expected_label]["correct"] += 1
        else:
            errors.append({
                "text": case["text"],
                "expected": expected_label,
                "predicted": predicted_label,
                "confidence": prediction["confidence"],
                "needs_review": prediction["needs_review"],
            })

        if prediction["needs_review"]:
            low_confidence.append({
                "text": case["text"],
                "expected": expected_label,
                "predicted": predicted_label,
                "confidence": prediction["confidence"],
            })

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0,
        "errors": errors,
        "low_confidence": low_confidence,
        "by_category": dict(by_category),
    }


def print_summary(summary):
    print(f"total={summary['total']}")
    print(f"correct={summary['correct']}")
    print(f"accuracy={summary['accuracy']:.4f}")
    print(f"errors={len(summary['errors'])}")
    print(f"low_confidence={len(summary['low_confidence'])}")

    print("\nby_category:")
    for label in sorted(summary["by_category"]):
        item = summary["by_category"][label]
        category_accuracy = item["correct"] / item["total"] if item["total"] else 0
        print(f"  {label}: {item['correct']}/{item['total']} ({category_accuracy:.4f})")

    if summary["errors"]:
        print("\nerrors:")
        for error in summary["errors"]:
            print(
                f"  {error['text']}: expected={error['expected']} "
                f"predicted={error['predicted']} confidence={error['confidence']} "
                f"needs_review={error['needs_review']}"
            )

    if summary["low_confidence"]:
        print("\nlow_confidence:")
        for item in summary["low_confidence"]:
            print(
                f"  {item['text']}: expected={item['expected']} "
                f"predicted={item['predicted']} confidence={item['confidence']}"
            )


def evaluate(csv_path=DEFAULT_EVALUATION_DATA_PATH):
    cases = load_evaluation_data(csv_path)
    predictions = predict_cases(cases)
    summary = summarize_results(cases, predictions)
    print_summary(summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate transaction classifier quality.")
    parser.add_argument("--data", default=DEFAULT_EVALUATION_DATA_PATH, help="驗收資料 CSV 路徑")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.data)
