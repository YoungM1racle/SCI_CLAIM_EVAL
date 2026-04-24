import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


LABELS = ("Supported", "Refuted")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SciClaimEval Task 1 predictions.")
    parser.add_argument("--gold", required=True, help="Path to gold JSON with labels.")
    parser.add_argument("--pred", required=True, help="Path to prediction JSON.")
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def label_stats(gold: List[str], pred: List[str], label: str) -> Tuple[float, float, float]:
    tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
    fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
    fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_individual(pred_path: Path, gold_path: Path) -> Dict[str, str]:
    pred_data = load_json(pred_path)
    gold_data = load_json(gold_path)

    pred_map = {item["claim_id"]: item["pred_label"] for item in pred_data}

    pred_labels: List[str] = []
    gold_labels: List[str] = []

    for item in gold_data:
        claim_id = item["claim_id"]
        if claim_id not in pred_map:
            print(f"Missing prediction for {claim_id}")
            continue
        pred_labels.append(pred_map[claim_id])
        gold_labels.append(item["label"])

    precisions = []
    recalls = []
    f1s = []
    for label in LABELS:
        precision, recall, f1 = label_stats(gold_labels, pred_labels, label)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    accuracy = safe_div(
        sum(1 for g, p in zip(gold_labels, pred_labels) if g.lower() == p.lower()),
        len(gold_labels),
    )

    return {
        "precision": f"{sum(precisions) / len(precisions) * 100:.1f}",
        "recall": f"{sum(recalls) / len(recalls) * 100:.1f}",
        "macro_f1": f"{sum(f1s) / len(f1s) * 100:.1f}",
        "accuracy": f"{accuracy * 100:.1f}",
        "total_samples": str(len(gold_labels)),
    }


def evaluate_pair_accuracy(pred_path: Path, gold_path: Path) -> Dict[str, str]:
    pred_data = load_json(pred_path)
    gold_data = load_json(gold_path)

    pred_map = {item["claim_id"]: item["pred_label"] for item in pred_data}
    groups: Dict[str, List[Dict[str, str]]] = {}

    for item in gold_data:
        pair_id = item.get("claim_id_pair", "")
        if pair_id == "no pair":
            continue
        groups.setdefault(pair_id, []).append(
            {
                "claim_id": item["claim_id"],
                "gold": item["label"],
                "pred": pred_map.get(item["claim_id"], ""),
            }
        )

    correct_pairs = 0
    for pair_id, pair_items in groups.items():
        if all(x["pred"].lower() == x["gold"].lower() for x in pair_items):
            correct_pairs += 1

    total_pairs = len(groups)
    pair_accuracy = safe_div(correct_pairs, total_pairs)
    return {
        "pair_accuracy": f"{pair_accuracy * 100:.1f}",
        "correct_pairs": str(correct_pairs),
        "total_pairs": str(total_pairs),
    }


def main() -> None:
    args = parse_args()
    gold = Path(args.gold)
    pred = Path(args.pred)

    individual = evaluate_individual(pred, gold)
    pair_scores = evaluate_pair_accuracy(pred, gold)

    print("Individual:", json.dumps(individual, ensure_ascii=False))
    print("Pair:", json.dumps(pair_scores, ensure_ascii=False))


if __name__ == "__main__":
    main()
