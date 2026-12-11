
from sacrebleu import corpus_bleu
from rouge_score import rouge_scorer


def calculate_text_metrics(references, predictions):
    """
    Calculate corpus BLEU and average ROUGE scores.

    Args:
        references: List of reference responses.
        predictions: List of generated responses.

    Returns:
        Dictionary containing BLEU, ROUGE-1, ROUGE-2 and ROUGE-L.
    """

    if len(references) != len(predictions):
        raise ValueError(
            "References and predictions must have the same length."
        )

    if not references:
        raise ValueError("Evaluation data cannot be empty.")

    references = [str(text).strip() for text in references]
    predictions = [str(text).strip() for text in predictions]

    if any(not text for text in references + predictions):
        raise ValueError("Empty reference or prediction detected.")

    # Corpus-level BLEU.
    bleu = corpus_bleu(
        predictions,
        [references],
    )

    # Per-example ROUGE.
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    rouge_scores = {
        "rouge1": [],
        "rouge2": [],
        "rougeL": [],
    }

    for reference, prediction in zip(references, predictions):
        scores = scorer.score(reference, prediction)

        for metric in rouge_scores:
            rouge_scores[metric].append(
                scores[metric].fmeasure
            )

    return {
        "bleu": round(bleu.score, 4),
        "rouge1": round(
            sum(rouge_scores["rouge1"]) / len(references), 4
        ),
        "rouge2": round(
            sum(rouge_scores["rouge2"]) / len(references), 4
        ),
        "rougeL": round(
            sum(rouge_scores["rougeL"]) / len(references), 4
        ),
    }
