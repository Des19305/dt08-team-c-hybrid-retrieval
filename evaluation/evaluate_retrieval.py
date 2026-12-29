"""Khung đánh giá retrieval: Recall@K, MRR@K, nDCG@K (nhị phân).

Chưa có tập dữ liệu đánh giá/nhãn thật nên script KHÔNG sinh số liệu nào.
Khi có file nhãn, truyền vào ``--qrels`` (JSON: {"query_id": {"relevant": [...], "retrieved": [...]}}).
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Dict, Sequence, Set


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    """Tỉ lệ tài liệu liên quan được tìm thấy trong top-k."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def mrr_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    """Nghịch đảo thứ hạng của tài liệu liên quan đầu tiên trong top-k."""
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    """nDCG với nhãn nhị phân."""
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(retrieved[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate(runs: Dict[str, Dict[str, Sequence[str]]], k: int = 5) -> Dict[str, float]:
    """Trung bình các metric trên tất cả query."""
    if not runs:
        raise ValueError("Không có dữ liệu đánh giá.")
    totals = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    for item in runs.values():
        rel, ret = set(item["relevant"]), list(item["retrieved"])
        totals["recall"] += recall_at_k(ret, rel, k)
        totals["mrr"] += mrr_at_k(ret, rel, k)
        totals["ndcg"] += ndcg_at_k(ret, rel, k)
    n = len(runs)
    return {f"Recall@{k}": totals["recall"] / n, f"MRR@{k}": totals["mrr"] / n, f"nDCG@{k}": totals["ndcg"] / n}


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá retrieval từ file kết quả có nhãn.")
    parser.add_argument("--qrels", required=True, help="Đường dẫn file JSON nhãn + kết quả truy hồi")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    with open(args.qrels, encoding="utf-8") as f:
        print(json.dumps(evaluate(json.load(f), args.k), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
