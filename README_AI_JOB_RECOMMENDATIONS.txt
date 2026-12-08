AI RESUME ANALYZER – AI JOB RECOMMENDATIONS UPDATE

Included: app.py, utils.py, index.html, result.html.

Changes:
1. Job recommendations are now generated dynamically by Gemini from the uploaded resume.
2. Existing RoBERTa model calculates semantic relevance for each AI-suggested role.
3. Existing predefined role catalogue remains only as a fallback if Gemini is unavailable.
4. Removed the post-analysis “Explore any job role with Gemini AI” form. The target role input remains on the first screen.
5. Removed the “Improve a resume bullet” section from the results page.
6. Consent on the first screen now covers Gemini-based recommendations and optional target-role analysis.

Integration:
- Back up your current files.
- Replace app.py and utils.py in project root.
- Replace templates/index.html and templates/result.html.
- Keep other files unchanged.
- Ensure GEMINI_API_KEY is set as an environment variable.
- Restart Flask and test with a PDF resume.

Testing: Python syntax and template structure checks should be run in your environment. A live Gemini request is not included in this package's verification.

Privacy: extracted resume text is sent to Google Gemini when the user consents. Disclose this clearly in your privacy notice.
