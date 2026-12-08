"""
Evaluate semantic resume/job-description similarity against human relevance labels.

Usage:
    python evaluate_model.py resume_match_evaluation.csv

CSV columns required:
    resume_text, job_description, human_relevance_1_to_5

Use real, consented/anonymized resume text and job descriptions.
Human relevance should be rated consistently:
1 = very poor fit, 2 = weak fit, 3 = partial fit, 4 = good fit, 5 = strong fit.

This evaluates ranking/association with human judgments. It does NOT establish
hiring accuracy, ATS accuracy, or fairness.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer, util

MODEL_NAME = "stsb-roberta-large"
REQUIRED_COLUMNS = {
    "resume_text",
    "job_description",
    "human_relevance_1_to_5",
}


def load_cases(csv_file):
    cases = []
    with open(csv_file, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))

        for line_number, row in enumerate(reader, start=2):
            resume = (row.get("resume_text") or "").strip()
            job = (row.get("job_description") or "").strip()
            label = (row.get("human_relevance_1_to_5") or "").strip()

            # Ignore completely blank template rows.
            if not resume and not job and not label:
                continue
            if not resume or not job or not label:
                raise ValueError(
                    f"Row {line_number}: resume_text, job_description and "
                    "human_relevance_1_to_5 must all be filled."
                )
            try:
                rating = float(label)
            except ValueError:
                raise ValueError(f"Row {line_number}: relevance rating must be numeric.")
            if rating < 1 or rating > 5:
                raise ValueError(f"Row {line_number}: relevance rating must be between 1 and 5.")
            cases.append({
                "case_id": row.get("case_id") or f"ROW-{line_number}",
                "resume": resume,
                "job": job,
                "rating": rating,
                "notes": row.get("notes", ""),
            })

    if len(cases) < 5:
        raise ValueError(
            f"At least 5 completed test pairs are required; found {len(cases)}. "
            "For a more meaningful result, aim for 30-50 diverse pairs."
        )
    return cases


def main():
    if len(sys.argv) != 2:
        print("Usage: python evaluate_model.py <evaluation.csv>")
        raise SystemExit(2)

    csv_file = Path(sys.argv[1])
    if not csv_file.exists():
        print(f"File not found: {csv_file}")
        raise SystemExit(2)

    try:
        cases = load_cases(csv_file)
    except Exception as exc:
        print(f"Input error: {exc}")
        raise SystemExit(2)

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    predicted = []
    human = []
    output_rows = []

    for start in range(0, len(cases), 8):
        batch = cases[start:start + 8]
        resume_embeddings = model.encode(
            [item["resume"] for item in batch],
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        job_embeddings = model.encode(
            [item["job"] for item in batch],
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        similarities = util.cos_sim(resume_embeddings, job_embeddings).diagonal().cpu().numpy()

        for item, similarity in zip(batch, similarities):
            # Match the app's display convention: clamp cosine similarity to 0-100%.
            score = round(float(np.clip(similarity, 0.0, 1.0)) * 100, 2)
            predicted.append(score)
            human.append(item["rating"])
            output_rows.append({
                "case_id": item["case_id"],
                "model_similarity_percent": score,
                "human_relevance_1_to_5": item["rating"],
                "notes": item["notes"],
            })

    pearson = pearsonr(predicted, human) if len(set(predicted)) > 1 and len(set(human)) > 1 else None
    spearman = spearmanr(predicted, human) if len(set(predicted)) > 1 and len(set(human)) > 1 else None

    output_file = csv_file.with_name(csv_file.stem + "_results.csv")
    with output_file.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)

    print("\nEVALUATION SUMMARY")
    print("------------------")
    print(f"Completed pairs: {len(cases)}")
    if pearson is None or spearman is None:
        print("Correlation unavailable: ratings or model scores have no variation.")
    else:
        print(f"Pearson correlation:  {pearson.statistic:.4f} (p={pearson.pvalue:.4g})")
        print(f"Spearman correlation: {spearman.statistic:.4f} (p={spearman.pvalue:.4g})")
    print(f"Per-case results saved to: {output_file}")
    print("\nInterpretation:")
    print("- Positive correlation means higher model scores tend to align with higher human ratings.")
    print("- A small sample gives unstable estimates; report the sample size.")
    print("- Correlation is not classification accuracy, hiring probability, or ATS accuracy.")
    print("- Have at least two reviewers rate a subset and resolve disagreements consistently.")


if __name__ == "__main__":
    main()
