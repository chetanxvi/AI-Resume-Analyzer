# Model Testing and Validation Guide

## Goal
Check whether the resume/job-description similarity score behaves sensibly against human relevance judgments. This is an evaluation exercise, not another application feature.

## Files
- `resume_match_evaluation_template.csv`: fill with real, anonymized/consented resume and job-description pairs.
- `evaluate_model.py`: runs the existing `stsb-roberta-large` sentence-transformer and compares its similarity scores with human ratings.

## Prepare the test data
1. Make a copy of the template named `resume_match_evaluation.csv`.
2. Enter at least 5 complete pairs; 30-50 diverse pairs is a better starting point.
3. Use the same resume with different job descriptions as well as different resumes.
4. Include varied roles, experience levels, resume lengths, and wording.
5. Rate relevance consistently:
   - 1 = very poor fit
   - 2 = weak fit
   - 3 = partial fit
   - 4 = good fit
   - 5 = strong fit
6. Ideally have two people independently rate some or all pairs. Resolve large disagreements before treating the labels as ground truth.
7. Remove names, phone numbers, email addresses, addresses, and other personal identifiers. Use data only with permission.

## Run
Activate the same virtual environment used by the project, then install nothing new if the existing `scipy`, `numpy`, `torch`, and `sentence-transformers` packages are available.

```powershell
python evaluate_model.py resume_match_evaluation.csv
```

The script creates `resume_match_evaluation_results.csv` with the model score and human rating for each pair.

## How to interpret
- Pearson correlation measures linear association between the model score and human rating.
- Spearman correlation measures whether the model generally ranks more relevant pairs higher.
- These metrics are descriptive, especially with small samples. Include sample size and do not claim general accuracy from a small dataset.
- Correlation is not ATS accuracy, hiring probability, or proof that the model is fair.
- A score such as 80% is a cosine-similarity display value, not an 80% chance of getting shortlisted.

## Manual functional test checklist
- Upload a valid text-based PDF.
- Upload a scanned/image-only PDF and confirm the app gives a clear message.
- Try a non-PDF file.
- Try an empty job description.
- Try a very long PDF / file over the configured upload limit.
- Test a resume with no email, phone, education heading, or projects heading.
- Test two job descriptions with similar wording but different requirements.
- Test a job description with skills absent from the resume.
- Confirm history saves the completed analysis and delete actions work.
- Confirm PDF report download still works after a fresh analysis.
- Check the terminal for exceptions and fix those before presenting the project.

## Suggested report wording
"On a manually reviewed dataset of N resume–job-description pairs, the model's similarity scores showed [report measured correlation]. These results indicate [carefully state observed relationship] within this test sample only. They do not establish ATS accuracy, hiring outcomes, or general performance across all job roles."
