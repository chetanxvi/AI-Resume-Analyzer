AI RESUME ANALYZER — GEMINI ROLE ANALYSIS ON FIRST SCREEN

WHAT CHANGED
- The home page now has a target job role field alongside resume upload.
- A user can upload a resume and enter any role title in one submission.
- Gemini generates the role profile during the initial /analyze request.
- The result page immediately displays the AI role analysis; there is no second role-search step.
- Job description is now optional when a role title is provided. If both are supplied, both the AI role profile and pasted job description are included in the comparison.
- Existing job-description-only workflow remains available.

REPLACE THESE FILES
1. app.py -> project root/app.py
2. utils.py -> project root/utils.py
3. index.html -> project root/templates/index.html
4. result.html -> project root/templates/result.html
Keep all other project files unchanged. Back up the current files first.

GEMINI CONFIGURATION
Set GEMINI_API_KEY on your local environment and in Render Environment settings. Do not commit the key to GitHub.

PowerShell local run:
$env:GEMINI_API_KEY="YOUR_KEY"
python app.py

PRIVACY
When a role title is supplied, the extracted resume text is sent to Google Gemini. The first page now asks for explicit consent before submission. Update the site's privacy notice accordingly.

BEHAVIOR ON GEMINI FAILURE
If the user supplied a job description, the normal analyzer still runs against that description and displays the Gemini error. If only a role title was supplied, the regular analyzer can still run using the title as a basic text target, while clearly displaying the Gemini error.

LIMITATIONS
Gemini-generated role profiles can be incomplete or inaccurate. Similarity is not an ATS score or hiring probability. Skill matching remains limited to the application's configured skill vocabulary.

TESTING
Run python -m py_compile app.py utils.py. A live Gemini request requires a valid key, available model access, quota, and network access.
