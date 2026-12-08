AI RESUME ANALYZER — FEATURE 2 UPDATE

Feature added: Indicative Job Role Recommendations

Files to replace in your existing project:
1. app.py
2. utils.py
3. templates/result.html (rename the included result.html to result.html)

Keep all other project files and folders unchanged. Back up your current files first.

What it does:
- Compares extracted resume text with 14 predefined job-role descriptions.
- Uses the existing SentenceTransformer model already loaded by app.py. It does not load a second model.
- Displays the top five roles ranked by cosine similarity.
- Shows configured role skills also detected in the resume.
- Includes the recommendations in the downloadable PDF report.

Important limitations:
- These are static role profiles, not live job vacancies.
- Similarity is not qualification, employability, hiring probability or an ATS score.
- Skill evidence uses the existing curated skill vocabulary and can miss synonyms or differently phrased skills.
- Existing resume-to-job-description match-score calculation is unchanged.

After replacing files, restart Flask and analyze a text-based PDF resume. The model may take time to load on the first run.
