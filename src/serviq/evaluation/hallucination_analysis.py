"""Auditable heuristic screening; flagged samples require human review."""


def analyze_hallucinations(records):
    """Flag unsupported-looking answers using lexical grounding as a triage aid.

    It is not a factuality classifier: absence of shared content words can flag
    paraphrases, while shared words do not prove correctness.
    """
    results = []
    for index, item in enumerate(records):
        context = str(item.get("context", item.get("instruction", ""))).lower()
        answer = str(item.get("prediction", item.get("response", ""))).lower()
        context_terms = {w for w in context.split() if len(w) > 3}
        answer_terms = {w for w in answer.split() if len(w) > 3}
        unsupported = sorted(answer_terms - context_terms)
        results.append({"index": index, "unsupported_term_count": len(unsupported),
                        "unsupported_terms": unsupported, "needs_human_review": bool(unsupported)})
    return {"method": "lexical_overlap_triage_only", "records": results,
            "review_required": sum(r["needs_human_review"] for r in results)}
