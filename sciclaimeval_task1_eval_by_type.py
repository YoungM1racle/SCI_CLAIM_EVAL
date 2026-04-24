import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_EVI_TYPES = ("table", "figure")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SciClaimEval Task 1 accuracy separately for table and figure samples."
    )
    parser.add_argument("--gold", required=True, help="Path to gold JSON with labels.")
    parser.add_argument("--pred", required=True, help="Path to prediction JSON.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def init_type_stats() -> Dict[str, Dict[str, int]]:
    return {
        evi_type: {
            "correct": 0,
            "evaluated_samples": 0,
            "gold_total": 0,
            "missing_predictions": 0,
            "correct_pairs": 0,
            "total_pairs": 0,
            "pairs_with_missing_predictions": 0,
        }
        for evi_type in DEFAULT_EVI_TYPES
    }


def ordered_evi_types(stats: Dict[str, Dict[str, int]]) -> List[str]:
    ordered_types = [evi_type for evi_type in DEFAULT_EVI_TYPES if evi_type in stats]
    ordered_types.extend(
        evi_type for evi_type in stats if evi_type not in DEFAULT_EVI_TYPES
    )
    return ordered_types


def evaluate_by_evi_type(pred_path: Path, gold_path: Path) -> Dict[str, Dict[str, str]]:
    pred_data = load_json(pred_path)
    gold_data = load_json(gold_path)

    pred_map = {item["claim_id"]: item["pred_label"] for item in pred_data}
    stats = init_type_stats()
    pair_groups: Dict[str, Dict[str, List[Dict[str, str]]]] = {}

    for item in gold_data:
        evi_type = item.get("evi_type", "unknown")
        if evi_type not in stats:
            stats[evi_type] = {
                "correct": 0,
                "evaluated_samples": 0,
                "gold_total": 0,
                "missing_predictions": 0,
                "correct_pairs": 0,
                "total_pairs": 0,
                "pairs_with_missing_predictions": 0,
            }

        stats[evi_type]["gold_total"] += 1

        claim_id = item["claim_id"]
        pair_id = item.get("claim_id_pair", "")
        if pair_id and pair_id != "no pair":
            pair_groups.setdefault(evi_type, {}).setdefault(pair_id, []).append(
                {
                    "claim_id": claim_id,
                    "gold": item["label"],
                }
            )

        if claim_id not in pred_map:
            print(f"Missing prediction for {claim_id}")
            stats[evi_type]["missing_predictions"] += 1
            continue

        stats[evi_type]["evaluated_samples"] += 1
        if pred_map[claim_id].lower() == item["label"].lower():
            stats[evi_type]["correct"] += 1

    results: Dict[str, Dict[str, str]] = {}
    for evi_type, groups in pair_groups.items():
        stats[evi_type]["total_pairs"] = len(groups)
        for pair_items in groups.values():
            has_missing = any(item["claim_id"] not in pred_map for item in pair_items)
            if has_missing:
                stats[evi_type]["pairs_with_missing_predictions"] += 1

            if all(
                pred_map.get(item["claim_id"], "").lower() == item["gold"].lower()
                for item in pair_items
            ):
                stats[evi_type]["correct_pairs"] += 1

    for evi_type in ordered_evi_types(stats):
        accuracy = safe_div(stats[evi_type]["correct"], stats[evi_type]["evaluated_samples"])
        pair_accuracy = safe_div(
            stats[evi_type]["correct_pairs"], stats[evi_type]["total_pairs"]
        )

        results[evi_type] = {
            "accuracy": f"{accuracy * 100:.1f}",
            "correct": str(stats[evi_type]["correct"]),
            "evaluated_samples": str(stats[evi_type]["evaluated_samples"]),
            "gold_total": str(stats[evi_type]["gold_total"]),
            "missing_predictions": str(stats[evi_type]["missing_predictions"]),
            "pair_accuracy": f"{pair_accuracy * 100:.1f}",
            "correct_pairs": str(stats[evi_type]["correct_pairs"]),
            "total_pairs": str(stats[evi_type]["total_pairs"]),
            "pairs_with_missing_predictions": str(
                stats[evi_type]["pairs_with_missing_predictions"]
            ),
        }

    return results


def main() -> None:
    args = parse_args()
    gold = Path(args.gold)
    pred = Path(args.pred)

    by_type = evaluate_by_evi_type(pred, gold)
    print("By type:", json.dumps(by_type, ensure_ascii=False))


if __name__ == "__main__":
    main()
