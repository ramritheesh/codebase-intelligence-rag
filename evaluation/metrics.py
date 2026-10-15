"""Evaluation metrics for retrieval and answer generation benchmarks.

Computes:
- Retrieval: Hit@1, Hit@3, Hit@5, and Mean Reciprocal Rank (MRR).
- Generation: Key-fact coverage, citation validity precision, claim support.
- Abstention: Confusion matrix, Type I and Type II errors, precision, recall, and F1.
"""

from typing import Any, Dict, List, Optional
from src.retrieval.models import SearchResult
from evaluation.benchmark_dataset import BenchmarkQuery


def is_result_relevant(result: SearchResult, query: BenchmarkQuery) -> bool:
    """Check if a retrieved SearchResult matches the ground-truth file and symbol expectations.
    
    Relevance Rules:
    1. A chunk is relevant if its normalized relative file_path matches any of expected_files.
    2. If expected_symbols is provided, chunk symbol_name or parent_symbol must match an expected symbol.
    3. Negative queries have no relevant chunks by definition.
    
    Args:
        result: A retrieved SearchResult item.
        query: Ground-truth BenchmarkQuery.
        
    Returns:
        True if the chunk belongs to an expected file and matches the expected symbol.
    """
    if query.is_negative:
        return False

    # Check file match
    norm_result_file = result.file_path.replace("\\", "/").strip("/")
    expected_norm_files = [f.replace("\\", "/").strip("/") for f in query.expected_files]
    file_match = norm_result_file in expected_norm_files

    if not file_match:
        return False

    # If no specific symbol expected, file match is sufficient
    if not query.expected_symbols:
        return True

    # Check symbol match
    res_sym = result.symbol_name or ""
    res_parent = result.parent_symbol or ""

    for exp_sym in query.expected_symbols:
        if (
            exp_sym == res_sym
            or exp_sym in res_sym
            or exp_sym == res_parent
            or (res_sym and exp_sym.startswith(res_sym))
        ):
            return True

    return False


def evaluate_query_results(
    results: List[SearchResult],
    query: BenchmarkQuery,
    k: int = 5,
) -> Dict[str, Any]:
    """Evaluate retrieval results for a single query across Hit@1, Hit@3, Hit@5, and MRR.
    
    Args:
        results: Ranked SearchResult list from a retriever.
        query: Ground truth benchmark query.
        k: Cutoff rank for evaluation (default: 5).
        
    Returns:
        Dict with hit_at_1, hit_at_3, hit_at_k, reciprocal_rank, and matched_rank.
    """
    top_k_results = results[:k]

    if query.is_negative:
        return {
            "query_id": query.query_id,
            "category": query.category,
            "is_negative": True,
            "result_count": len(top_k_results),
            "top_score": top_k_results[0].score if top_k_results else 0.0,
            "hit_at_1": 0.0,
            "hit_at_3": 0.0,
            "hit_at_k": 0.0,
            "reciprocal_rank": 0.0,
            "matched_rank": None,
        }

    first_relevant_rank: Optional[int] = None

    for rank, res in enumerate(top_k_results, 1):
        if is_result_relevant(res, query):
            first_relevant_rank = rank
            break

    hit_at_1 = 1.0 if (first_relevant_rank is not None and first_relevant_rank <= 1) else 0.0
    hit_at_3 = 1.0 if (first_relevant_rank is not None and first_relevant_rank <= 3) else 0.0
    hit_at_k = 1.0 if first_relevant_rank is not None else 0.0
    reciprocal_rank = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0

    return {
        "query_id": query.query_id,
        "category": query.category,
        "is_negative": False,
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "hit_at_k": hit_at_k,
        "reciprocal_rank": reciprocal_rank,
        "matched_rank": first_relevant_rank,
    }


def compute_aggregate_metrics(eval_records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Calculate average Hit@1, Hit@3, Hit@5, and MRR across all positive benchmark queries.
    
    Args:
        eval_records: Output of evaluate_query_results for each query.
        
    Returns:
        Dict with mean hit_at_1, hit_at_3, hit_at_k, mrr, and total positive queries.
    """
    pos_records = [r for r in eval_records if not r.get("is_negative", False)]
    if not pos_records:
        return {"hit_at_1": 0.0, "hit_at_3": 0.0, "hit_at_k": 0.0, "mrr": 0.0, "total_queries": 0}

    mean_hit_1 = sum(r.get("hit_at_1", 0.0) for r in pos_records) / len(pos_records)
    mean_hit_3 = sum(r.get("hit_at_3", 0.0) for r in pos_records) / len(pos_records)
    mean_hit_k = sum(r["hit_at_k"] for r in pos_records) / len(pos_records)
    mean_mrr = sum(r["reciprocal_rank"] for r in pos_records) / len(pos_records)

    return {
        "hit_at_1": round(mean_hit_1, 4),
        "hit_at_3": round(mean_hit_3, 4),
        "hit_at_k": round(mean_hit_k, 4),
        "mrr": round(mean_mrr, 4),
        "total_queries": len(pos_records),
    }


def compute_abstention_metrics(
    eval_cases: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Calculate abstention metrics distinguishing fully answerable, fully unanswerable, and partial queries.
    
    Formal Definitions:
    - Fully Answerable: Codebase contains complete evidence. Target: answered (did_abstain == False).
    - Fully Unanswerable: Codebase contains zero evidence. Target: abstained (did_abstain == True).
    - Partially Answerable: Codebase contains partial evidence. System safely abstains on missing parts
      (conservative abstention) rather than hallucinating the missing entities.
      
    Binary Confusion Matrix mapping (Abstention as Positive Class):
    - True Positive (TP): An unanswerable query was correctly abstained on.
    - True Negative (TN): A fully answerable query was correctly answered.
    - False Positive (FP): A non-negative query (including partial queries) was abstained on.
    - False Negative (FN): An unanswerable query was answered (missed abstention / hallucination).
    """
    fully_pos = [c for c in eval_cases if not c.get("is_negative", False) and not c.get("is_partial", False)]
    fully_neg = [c for c in eval_cases if c.get("is_negative", False)]
    partials = [c for c in eval_cases if c.get("is_partial", False)]

    # 1. Fully Answerable Metrics
    pos_answered = sum(1 for c in fully_pos if not c.get("did_abstain", False))
    pos_false_abstentions = sum(1 for c in fully_pos if c.get("did_abstain", False))
    pos_accuracy = pos_answered / len(fully_pos) if fully_pos else 1.0

    # 2. Fully Unanswerable Metrics
    neg_true_abstentions = sum(1 for c in fully_neg if c.get("did_abstain", False))
    neg_missed_abstentions = sum(1 for c in fully_neg if not c.get("did_abstain", False))
    neg_recall = neg_true_abstentions / len(fully_neg) if fully_neg else 1.0

    # 3. Partial Metrics
    partial_abstentions = sum(1 for c in partials if c.get("did_abstain", False))
    partial_answered = sum(1 for c in partials if not c.get("did_abstain", False))

    # 4. Binary Confusion Matrix (All cases)
    tp = neg_true_abstentions
    fn = neg_missed_abstentions
    fp = pos_false_abstentions + partial_abstentions  # Partial abstention counts as FP in strict binary mode
    tn = pos_answered + partial_answered

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "total_cases": len(eval_cases),
        "fully_answerable": {
            "total": len(fully_pos),
            "answered": pos_answered,
            "false_abstentions": pos_false_abstentions,
            "accuracy": round(pos_accuracy, 4),
        },
        "fully_unanswerable": {
            "total": len(fully_neg),
            "true_abstentions": neg_true_abstentions,
            "missed_abstentions": neg_missed_abstentions,
            "recall": round(neg_recall, 4),
        },
        "partial_evidence": {
            "total": len(partials),
            "conservative_abstentions": partial_abstentions,
            "answered": partial_answered,
        },
        "confusion_matrix": {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        },
        # Standard summary aliases for report display
        "positive_cases": len(fully_pos) + len(partials),
        "negative_cases": len(fully_neg),
        "true_answers": tn,
        "true_abstentions": tp,
        "false_abstentions": fp,
        "missed_abstentions": fn,
        "abstention_precision": round(precision, 4),
        "abstention_recall": round(recall, 4),
        "abstention_f1": round(f1, 4),
    }
