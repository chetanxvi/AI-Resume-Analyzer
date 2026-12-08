"""
Technical skill extraction using a curated vocabulary and phrase matching.
This replaces the incorrect assumption that a general-purpose NER model
will return a SKILL entity label.
"""
import re

SKILL_ALIASES = {
    "Python": ["python"], "Java": ["java"], "C": ["c programming", "c language"],
    "C++": ["c++", "cpp"], "C#": ["c#", "c sharp"],
    "JavaScript": ["javascript", "js"], "TypeScript": ["typescript"],
    "SQL": ["sql", "structured query language"], "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"], "MongoDB": ["mongodb", "mongo db"],
    "Flask": ["flask"], "Django": ["django"], "FastAPI": ["fastapi", "fast api"],
    "REST API": ["rest api", "restful api", "restful services"],
    "React": ["react", "reactjs", "react.js"], "Node.js": ["node.js", "nodejs"],
    "HTML": ["html"], "CSS": ["css"], "Git": ["git", "github", "gitlab"],
    "Docker": ["docker"], "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"], "Azure": ["microsoft azure", "azure"],
    "Google Cloud": ["google cloud", "gcp"], "Linux": ["linux"],
    "Windows": ["windows"], "Bash": ["bash", "shell scripting"],
    "PowerShell": ["powershell"], "Data Structures": ["data structures", "dsa", "data structure"],
    "Algorithms": ["algorithms", "algorithm design"],
    "Machine Learning": ["machine learning", "ml"], "Deep Learning": ["deep learning"],
    "NLP": ["natural language processing", "nlp"], "Computer Vision": ["computer vision"],
    "TensorFlow": ["tensorflow"], "PyTorch": ["pytorch"], "Pandas": ["pandas"],
    "NumPy": ["numpy"], "Scikit-learn": ["scikit-learn", "sklearn"],
    "Excel": ["microsoft excel", "excel"], "Power BI": ["power bi"],
    "Tableau": ["tableau"], "Statistics": ["statistics", "statistical analysis"],
    "Networking": ["computer networking", "networking"], "TCP/IP": ["tcp/ip", "tcp ip", "transmission control protocol/internet protocol"],
    "DNS": ["dns", "domain name system"], "HTTP": ["http", "https"],
    "Routing and Switching": ["routing and switching", "routing & switching", "routing/switching", "router and switch configuration", "router configuration and switch configuration"],
    "IP Addressing and Subnetting": ["ip addressing and subnetting", "ip addressing", "subnetting", "subnet masks", "subnet mask"],
    "VLANs": ["vlans", "vlan", "virtual lans", "virtual local area networks"],
    "Firewall Configuration": ["firewall configuration", "firewall management", "firewall rules", "firewall policy configuration"],
    "Network Troubleshooting": ["network troubleshooting", "network diagnostics", "connectivity troubleshooting", "troubleshooting network issues"],
    "VPN": ["vpn", "vpns", "virtual private network", "virtual private networks"],
    "Network Monitoring": ["network monitoring", "network performance monitoring", "network monitoring tools"],
    "DHCP": ["dhcp", "dynamic host configuration protocol"],
    "Cisco Packet Tracer": ["cisco packet tracer", "packet tracer"],
    "Wireshark": ["wireshark"], "Nmap": ["nmap"], "SIEM": ["siem", "security information and event management"],
    "Splunk": ["splunk"], "IBM QRadar": ["qradar", "ibm qradar"],
    "Microsoft Sentinel": ["microsoft sentinel", "azure sentinel"],
    "Incident Response": ["incident response", "incident handling"],
    "Threat Hunting": ["threat hunting"], "Threat Intelligence": ["threat intelligence"],
    "Vulnerability Assessment": ["vulnerability assessment", "vulnerability scanning"],
    "Penetration Testing": ["penetration testing", "pentesting", "pen testing"],
    "OWASP": ["owasp", "owasp top 10"], "Burp Suite": ["burp suite"],
    "Metasploit": ["metasploit"], "Kali Linux": ["kali linux"],
    "Firewall": ["firewall", "firewalls"],
    "IDS/IPS": ["ids/ips", "ids", "ips", "intrusion detection", "intrusion prevention"],
    "Endpoint Detection and Response": ["edr", "endpoint detection and response"],
    "Malware Analysis": ["malware analysis"],
    "Digital Forensics": ["digital forensics", "computer forensics"],
    "Cryptography": ["cryptography", "encryption"],
    "Risk Assessment": ["risk assessment", "security risk analysis"],
    "Access Control": ["access control", "identity and access management", "iam"],
    "Active Directory": ["active directory"],
    "Agile": ["agile", "scrum"], "Communication": ["communication", "written communication", "verbal communication"],
    "Problem Solving": ["problem solving", "analytical thinking"],
    "Teamwork": ["teamwork", "collaboration"],
    # UI/UX, product and visual design vocabulary
    "Figma": ["figma"], "Adobe XD": ["adobe xd", "xd"], "Sketch": ["sketch app", "sketch"],
    "Adobe Photoshop": ["photoshop", "adobe photoshop"],
    "Adobe Illustrator": ["illustrator", "adobe illustrator"],
    "Wireframing": ["wireframing", "wireframes", "wireframe"],
    "Prototyping": ["prototyping", "prototype", "prototypes", "interactive prototype"],
    "User Research": ["user research", "ux research"],
    "Usability Testing": ["usability testing", "usability test"],
    "User Interviews": ["user interviews", "user interview"],
    "User Personas": ["user personas", "personas"],
    "Information Architecture": ["information architecture"],
    "User Journey Mapping": ["user journey mapping", "journey mapping", "user journey"],
    "Interaction Design": ["interaction design", "interaction patterns"],
    "Visual Design": ["visual design"], "UI Design": ["ui design", "user interface design"],
    "UX Design": ["ux design", "user experience design"],
    "Typography": ["typography"], "Color Theory": ["color theory", "colour theory"],
    "Design Systems": ["design systems", "design system"],
    "Accessibility": ["accessibility", "wcag", "web content accessibility guidelines"],
    "Responsive Design": ["responsive design", "responsive web design"],
    "Design Thinking": ["design thinking"], "Mockups": ["mockups", "mock-up", "mock ups"],
    "Component Libraries": ["component libraries", "component library"],
    "CSS Flexbox": ["css flexbox", "flexbox"], "CSS Grid": ["css grid"],
    "Tailwind CSS": ["tailwind css", "tailwind"], "Bootstrap": ["bootstrap"],
    "Sass": ["sass", "scss"], "Vue.js": ["vue.js", "vuejs"], "Angular": ["angular"],
    # Additional role-intelligence vocabulary
    "Microservices": ["microservices", "microservice architecture"],
    "GraphQL": ["graphql"], "Redis": ["redis"], "Spring Boot": ["spring boot"],
    "Express.js": ["express.js", "express js"], "FastAPI": ["fastapi", "fast api"],
    "CI/CD": ["ci/cd", "continuous integration", "continuous delivery", "continuous deployment"],
    "Terraform": ["terraform"], "Ansible": ["ansible"], "Jenkins": ["jenkins"],
    "Prometheus": ["prometheus"], "Monitoring": ["monitoring", "observability"],
    "Cloud Computing": ["cloud computing", "cloud platforms"], "Cloud Security": ["cloud security"],
    "IAM": ["iam", "identity and access management"], "Log Analysis": ["log analysis", "security log analysis"],
    "Web Application Security": ["web application security", "web app security"],
    "Security Fundamentals": ["security fundamentals", "information security fundamentals"],
    "Data Analysis": ["data analysis", "data analytics"], "Data Cleaning": ["data cleaning", "data cleansing"],
    "Data Visualization": ["data visualization", "data visualisation"], "Business Intelligence": ["business intelligence", "bi reporting"],
    "ETL": ["etl", "extract transform load"], "A/B Testing": ["a/b testing", "ab testing"],
    "Model Evaluation": ["model evaluation", "model validation"], "MLOps": ["mlops"],
    "Database Design": ["database design", "schema design"], "Database Administration": ["database administration", "database administration (dba)"],
    "Backup and Recovery": ["backup and recovery", "database backup", "disaster recovery"],
    "Performance Tuning": ["performance tuning", "query optimization", "query optimisation"],
    "Data Modeling": ["data modeling", "data modelling"], "Oracle Database": ["oracle database", "oracle db"],
    "Software Testing": ["software testing", "software test"], "Manual Testing": ["manual testing"],
    "Test Cases": ["test cases", "test case design"], "Bug Tracking": ["bug tracking", "defect tracking"],
    "Regression Testing": ["regression testing"], "API Testing": ["api testing"],
    "Test Planning": ["test planning", "test strategy"], "Selenium": ["selenium"],
    "Playwright": ["playwright"], "Cypress": ["cypress"], "Pytest": ["pytest"],
    "JMeter": ["jmeter", "apache jmeter"], "Authentication": ["authentication", "oauth", "jwt"],
    "Scripting": ["scripting", "automation scripting"], "Product Analytics": ["product analytics"],
}

def _contains_phrase(text, phrase):
    pattern = r"(?<![a-z0-9+#])" + re.escape(phrase.lower()) + r"(?![a-z0-9+#])"
    return re.search(pattern, text.lower()) is not None

def extract_skills(text):
    if not text:
        return []
    return sorted(
        [name for name, aliases in SKILL_ALIASES.items()
         if any(_contains_phrase(text, alias) for alias in aliases)],
        key=str.lower
    )

def compare_skills(resume_text, job_description):
    resume_skills = set(extract_skills(resume_text))
    required_skills = set(extract_skills(job_description))
    return {
        "resume_skills": sorted(resume_skills, key=str.lower),
        "required_skills": sorted(required_skills, key=str.lower),
        "matched_skills": sorted(resume_skills & required_skills, key=str.lower),
        "missing_skills": sorted(required_skills - resume_skills, key=str.lower),
    }


def compare_dynamic_skills(resume_text, skill_names):
    """Compare AI-provided role skills using canonical aliases plus conservative phrase matching.

    Canonical skills use the same configured vocabulary as the standard skill inventory,
    so e.g. TCP/IP and TCP IP are treated consistently. Unknown role-specific phrases
    still require an explicit phrase match.
    """
    raw_text = re.sub(r"\\s+", " ", (resume_text or "")).lower()
    detected_canonical = set(extract_skills(resume_text or ""))
    matched, missing = [], []
    seen = set()

    for raw in (skill_names or []):
        skill = re.sub(r"\\s+", " ", str(raw or "")).strip(" .,:;-")
        key = skill.casefold()
        if not skill or key in seen:
            continue
        seen.add(key)

        canonical = next(
            (name for name in SKILL_ALIASES if name.casefold() == key),
            None
        )
        if canonical and canonical in detected_canonical:
            matched.append(skill)
            continue

        aliases = SKILL_ALIASES.get(canonical, [skill]) if canonical else [skill]
        found = any(_contains_phrase(raw_text, alias) for alias in aliases)
        (matched if found else missing).append(skill)

    return {"matched_skills": matched, "missing_skills": missing}


def build_match_explanation(resume_text, required_skills, matched_skills, missing_skills, similarity_score):
    """Build transparent evidence notes; this is not model feature attribution."""
    text = resume_text or ""
    sentences = [re.sub(r"\s+", " ", x).strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if x.strip()]
    evidence = []
    for skill in (matched_skills or []):
        hits = []
        for sentence in sentences:
            if _contains_phrase(sentence, skill):
                hits.append(sentence[:280])
            if len(hits) >= 2:
                break
        if hits:
            evidence.append({"skill": skill, "snippets": hits})
    total = len(set(required_skills or []))
    matched_count = len(set(matched_skills or []))
    coverage = round((matched_count / total) * 100, 1) if total else None
    return {
        "similarity_score": similarity_score,
        "required_skill_count": total,
        "matched_skill_count": matched_count,
        "missing_skill_count": len(set(missing_skills or [])),
        "skill_coverage": coverage,
        "evidence": evidence[:12],
        "interpretation": (
            "The semantic similarity score compares the resume and target-role text embeddings. "
            "It is not a breakdown of model feature contributions. The evidence below shows explicit "
            "resume sentences containing matched skill phrases; it may omit synonyms or implied experience."
        ),
    }


def build_skill_evidence_report(resume_text, required_skills, preferred_skills=None):
    """Classify each target skill and attach resume sentence evidence.

    Matched = a configured alias/full phrase appears in one resume sentence.
    Partial = at least 60% of the meaningful words of a multiword skill appear
              together in one sentence (minimum two words).
    Missing = neither condition is met. This is lexical evidence, not proof
              of proficiency or semantic model attribution.
    """
    raw = resume_text or ""
    sentences = [
        re.sub(r"\s+", " ", item).strip()
        for item in re.split(r"(?<=[.!?])\s+|\n+", raw)
        if item.strip()
    ]
    stop_words = {"and", "or", "the", "of", "for", "with", "to", "in", "on", "using"}
    results = []

    def classify(skill, category):
        skill = str(skill or "").strip()
        if not skill:
            return
        canonical = next(
            (name for name in SKILL_ALIASES
             if name.casefold() == skill.casefold()), None
        )
        aliases = SKILL_ALIASES.get(canonical, [skill]) if canonical else [skill]
        exact_hits = []
        for sentence in sentences:
            if any(_contains_phrase(sentence, alias) for alias in aliases):
                exact_hits.append(sentence[:320])
            if len(exact_hits) >= 2:
                break
        if exact_hits:
            status, snippets = "Matched", exact_hits
            reason = "A configured skill phrase or alias appears explicitly in this resume text."
        else:
            # Related evidence can support Partial, but must not silently become Matched.
            related_aliases = {
                "Routing and Switching": ["routing", "switching", "router", "switches"],
                "IP Addressing and Subnetting": ["ip address", "subnet", "subnetting"],
                "VLANs": ["vlan", "virtual lan"],
                "Firewall Configuration": ["firewall"],
                "Network Troubleshooting": ["troubleshoot network", "network issue", "connectivity issue"],
                "Network Monitoring": ["network monitor", "network monitoring", "monitor network"],
            }
            related_hit = None
            for sentence in sentences:
                if any(_contains_phrase(sentence, phrase) for phrase in related_aliases.get(skill, [])):
                    related_hit = sentence[:320]
                    break
            if related_hit:
                results.append({
                    "skill": skill, "category": category, "status": "Partial",
                    "snippets": [related_hit],
                    "reason": "Related networking terminology appears, but the resume does not explicitly demonstrate the complete target skill."
                })
                return
            tokens = [
                token for token in re.findall(r"[a-zA-Z0-9+#.]+", skill.lower())
                if token not in stop_words and len(token) > 1
            ]
            partial_hit = None
            if len(tokens) >= 2:
                threshold = max(2, int(len(tokens) * 0.6 + 0.999))
                for sentence in sentences:
                    sentence_lower = sentence.lower()
                    present = [token for token in tokens if _contains_phrase(sentence_lower, token)]
                    if len(set(present)) >= threshold:
                        partial_hit = sentence[:320]
                        break
            if partial_hit:
                status, snippets = "Partial", [partial_hit]
                reason = "Some meaningful words from this multi-word skill appear together, but the full skill phrase was not found."
            else:
                status, snippets = "Missing", []
                reason = "No explicit phrase or sufficiently close lexical evidence was found in the extracted resume text."
        results.append({
            "skill": skill, "category": category, "status": status,
            "snippets": snippets, "reason": reason
        })

    seen = set()
    for category, skills in (("Required", required_skills or []), ("Preferred", preferred_skills or [])):
        for skill in skills:
            key = str(skill).strip().casefold()
            if key and key not in seen:
                seen.add(key)
                classify(skill, category)

    counts = {
        status.lower(): sum(1 for item in results if item["status"] == status)
        for status in ("Matched", "Partial", "Missing")
    }
    return {
        "items": results,
        "total": len(results),
        "matched_count": counts["matched"],
        "partial_count": counts["partial"],
        "missing_count": counts["missing"],
        "method_note": (
            "Matched requires an explicit configured phrase or alias. Partial is a conservative "
            "word-overlap signal for multi-word skills. Missing means no supporting lexical evidence "
            "was found in the extracted text; it does not prove the candidate lacks the skill. "
            "This report does not measure proficiency."
        )
    }


# ---------------- Candidate profile extraction ----------------
# These are rule-based heuristics, not guaranteed identity/education parsers.

def _clean_lines(text):
    return [re.sub(r"\s+", " ", line).strip(" \t•|") for line in text.splitlines() if line.strip()]

def _extract_section(lines, headings, stop_headings, max_lines=18):
    start = None
    for i, line in enumerate(lines):
        normalized = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if normalized in headings:
            start = i + 1
            break
    if start is None:
        return []
    collected = []
    for line in lines[start:]:
        normalized = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if normalized in stop_headings:
            break
        if len(collected) >= max_lines:
            break
        collected.append(line)
    return collected

def extract_candidate_profile(text):
    lines = _clean_lines(text)
    full_text = "\n".join(lines)

    email_match = re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", full_text, re.I)
    phone_candidates = re.findall(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{5,10}(?!\w)", full_text)
    phone = None
    for candidate in phone_candidates:
        digits = re.sub(r"\D", "", candidate)
        if 10 <= len(digits) <= 13:
            phone = candidate.strip()
            break

    # Name heuristic: first plausible short line before contact information.
    candidate_name = None
    for line in lines[:12]:
        low = line.lower()
        if "@" in line or re.search(r"\d", line):
            continue
        if any(word in low for word in ["resume", "curriculum vitae", "linkedin", "github", "portfolio"]):
            continue
        words = line.split()
        if 2 <= len(words) <= 4 and len(line) <= 45 and all(re.match(r"^[A-Za-z][A-Za-z.'-]*$", w) for w in words):
            candidate_name = line
            break

    education_headings = {"education", "academic background", "educational qualifications", "academics"}
    experience_headings = {"experience", "work experience", "professional experience", "internships", "employment"}
    project_headings = {"projects", "academic projects", "personal projects", "project experience"}
    skills_headings = {"skills", "technical skills", "core skills", "technical expertise"}

    all_headings = education_headings | experience_headings | project_headings | skills_headings | {
        "summary", "profile", "objective", "certifications", "achievements", "contact", "declaration"
    }
    education_lines = _extract_section(lines, education_headings, all_headings - education_headings, 12)
    experience_lines = _extract_section(lines, experience_headings, all_headings - experience_headings, 14)
    project_lines = _extract_section(lines, project_headings, all_headings - project_headings, 14)

    college = None
    for line in education_lines + lines:
        if re.search(r"\b(university|college|institute|school of|polytechnic)\b", line, re.I):
            college = line[:140]
            break

    degree = None
    degree_pattern = re.compile(
        r"\b(B\.?\s?Tech|B\.?\s?E\.?|M\.?\s?Tech|M\.?\s?E\.?|BCA|MCA|BSc|MSc|Bachelor(?:'s)?|Master(?:'s)?|"
        r"Diploma|Ph\.?\s?D\.?|BBA|MBA)\b",
        re.I,
    )
    for line in education_lines:
        if degree_pattern.search(line):
            degree = line[:160]
            break

    year_matches = re.findall(r"\b(?:19|20)\d{2}\b", "\n".join(education_lines))
    graduation_year = year_matches[-1] if year_matches else None

    experience_years = None
    exp_match = re.search(r"\b(\d+(?:\.\d+)?)\s*\+?\s*years?\s+(?:of\s+)?(?:experience| exp)\b", full_text, re.I)
    if exp_match:
        experience_years = exp_match.group(1) + " years"
    elif re.search(r"\bfresher\b|\bentry[- ]level\b", full_text, re.I):
        experience_years = "Fresher / entry-level (as stated)"

    return {
        "name": candidate_name,
        "email": email_match.group(0) if email_match else None,
        "phone": phone,
        "degree": degree,
        "college": college,
        "graduation_year": graduation_year,
        "experience": experience_years,
        "education_details": education_lines[:8],
        "experience_details": experience_lines[:8],
        "project_details": project_lines[:8],
    }


# ---------------- Resume quality evaluation ----------------
def evaluate_resume_quality(text):
    """Transparent heuristic checks; not an ATS score or hiring prediction."""
    raw = text or ""
    lower = raw.lower()
    words = re.findall(r"\b[\w+#.-]+\b", raw)
    word_count = len(words)

    section_patterns = {
        "Contact information": r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        "Education": r"\b(education|academic background|qualification)\b",
        "Skills": r"\b(technical skills|skills|core competencies)\b",
        "Projects": r"\b(projects|academic projects|personal projects)\b",
        "Experience": r"\b(experience|internship|employment|work history)\b",
    }
    found_sections = [name for name, pattern in section_patterns.items()
                      if re.search(pattern, raw, re.I)]
    missing_sections = [name for name in section_patterns if name not in found_sections]

    action_verbs = [
        "developed", "built", "designed", "implemented", "created", "managed",
        "led", "improved", "optimized", "automated", "analyzed", "deployed",
        "integrated", "engineered", "delivered", "tested", "configured",
        "maintained", "achieved", "reduced", "increased"
    ]
    found_action_verbs = sorted({v for v in action_verbs
                                 if re.search(r"\b" + re.escape(v) + r"\b", lower)})
    quantified_items = re.findall(
        r"\b\d+(?:\.\d+)?\s*(?:%|percent|users|clients|projects|months|years|"
        r"hours|days|k|m|million|thousand)?\b", lower
    )
    bullet_lines = [line for line in raw.splitlines()
                    if re.match(r"^\s*([•●▪\-*]|\d+[.)])\s+", line)]
    project_section = extract_candidate_profile(raw).get("project_details", [])
    project_lines = [line for line in project_section if len(line.split()) >= 5]

    # Component scores add to 100. Every rule is intentionally simple and explainable.
    section_score = round(25 * len(found_sections) / len(section_patterns))
    contact_score = 10 if re.search(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", raw) else 0
    phone_found = bool(re.search(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{5,10}(?!\w)", raw))
    contact_score += 5 if phone_found else 0
    length_score = 15 if 250 <= word_count <= 900 else (10 if 150 <= word_count < 250 or 901 <= word_count <= 1200 else (5 if 80 <= word_count < 150 or 1201 <= word_count <= 1600 else 0))
    action_score = min(15, len(found_action_verbs) * 3)
    metrics_score = min(15, len(quantified_items) * 3)
    project_score = 15 if len(project_lines) >= 2 else (8 if project_section else 0)
    overall = section_score + contact_score + length_score + action_score + metrics_score + project_score

    checks = [
        {"name": "Section completeness", "score": section_score, "max": 25,
         "detail": f"{len(found_sections)} of {len(section_patterns)} common sections detected."},
        {"name": "Contact information", "score": contact_score, "max": 15,
         "detail": ("Email detected" if contact_score >= 10 else "Email not detected") +
                   ("; phone detected." if phone_found else "; phone not detected.")},
        {"name": "Resume length", "score": length_score, "max": 15,
         "detail": f"Approximately {word_count} words. A useful length depends on career stage and local expectations."},
        {"name": "Action-oriented language", "score": action_score, "max": 15,
         "detail": f"{len(found_action_verbs)} distinct action verbs detected."},
        {"name": "Quantified details", "score": metrics_score, "max": 15,
         "detail": f"{len(quantified_items)} number/metric-like expressions detected."},
        {"name": "Project descriptions", "score": project_score, "max": 15,
         "detail": f"{len(project_lines)} descriptive lines detected under a recognized Projects heading."},
    ]

    recommendations = []
    if missing_sections:
        recommendations.append("Consider adding clearly labelled sections where relevant: " + ", ".join(missing_sections) + ".")
    if not contact_score or contact_score < 15:
        recommendations.append("Check that your professional email address and phone number are easy to find.")
    if word_count < 250:
        recommendations.append("Your resume is quite short by this heuristic. Add relevant detail only where it improves clarity.")
    elif word_count > 900:
        recommendations.append("Review whether every section is relevant and concise; remove repetition rather than deleting useful evidence.")
    if len(found_action_verbs) < 3:
        recommendations.append("Describe your contribution with specific action verbs such as developed, implemented, tested or analyzed—only when accurate.")
    if len(quantified_items) < 2:
        recommendations.append("Where truthful, include measurable outcomes (for example, scale, time saved, users served or test results).")
    if not project_lines:
        recommendations.append("If you have relevant projects, add a Projects section with the problem, your contribution, technologies and outcome.")

    return {
        "score": overall,
        "checks": checks,
        "found_sections": found_sections,
        "missing_sections": missing_sections,
        "word_count": word_count,
        "recommendations": recommendations,
        "label": "Heuristic resume quality indicator",
    }


# ---------------- Resume content improvement suggestions ----------------
def analyze_resume_content(text):
    """Find potentially vague resume wording without inventing candidate achievements."""
    raw = text or ""
    lines = [re.sub(r"\s+", " ", line).strip(" \t•●▪-*") for line in raw.splitlines()]
    lines = [line for line in lines if len(line.split()) >= 3]

    weak_phrases = {
        "hardworking": "Replace self-descriptions with evidence: describe a task you completed and its outcome.",
        "team player": "Show how you collaborated: name your contribution, the team context and the result.",
        "quick learner": "Give an example of a tool or concept you learned and how you applied it.",
        "responsible for": "Use a precise action verb to explain what you personally did.",
        "worked on": "State your specific contribution, the tools or methods used, and the outcome.",
        "helped with": "Clarify your direct contribution rather than using a vague supporting phrase.",
        "good communication": "Provide evidence such as presentations, documentation, stakeholder coordination or support.",
        "excellent communication": "Replace this claim with a concrete example of communication in practice.",
        "seeking a challenging": "Use a concise role-focused summary describing your relevant strengths and target.",
        "to obtain a position": "Replace this generic objective with a short summary of relevant skills and career direction.",
    }

    phrase_findings = []
    seen = set()
    for line in lines:
        low = line.lower()
        for phrase, advice in weak_phrases.items():
            if phrase in low and phrase not in seen:
                phrase_findings.append({
                    "phrase": phrase,
                    "example": line[:220],
                    "advice": advice,
                })
                seen.add(phrase)

    # Bullet-like lines or concise achievement-style lines.
    bullet_candidates = []
    for original in raw.splitlines():
        cleaned = re.sub(r"^\s*(?:[•●▪*-]|\d+[.)])\s*", "", original).strip()
        if len(cleaned.split()) >= 5 and len(cleaned) <= 260:
            bullet_candidates.append(cleaned)

    vague_bullets = []
    for line in bullet_candidates:
        low = line.lower()
        if re.search(r"\b(worked on|helped with|responsible for|involved in|participated in)\b", low):
            vague_bullets.append({
                "text": line[:220],
                "advice": "Specify your own action, the technology or method, and the outcome. Add a metric only if you can verify it."
            })

    no_metric_count = sum(
        1 for line in bullet_candidates
        if not re.search(r"\b\d+(?:\.\d+)?\s*(?:%|users?|clients?|projects?|months?|years?|hours?|days?)?\b", line, re.I)
    )

    recommendations = []
    if phrase_findings:
        recommendations.append("Replace generic claims with evidence from actual projects, coursework, internships or responsibilities.")
    if vague_bullets:
        recommendations.append("Rewrite vague bullet points to show your individual contribution and the result.")
    if bullet_candidates and no_metric_count:
        recommendations.append("Where accurate, add scale or outcomes to some bullet points (for example, dataset size, response time, test coverage or users served).")
    if not bullet_candidates:
        recommendations.append("Use concise bullet points under Projects, Experience and relevant activities to make contributions easier to scan.")

    return {
        "phrase_findings": phrase_findings[:8],
        "vague_bullets": vague_bullets[:8],
        "bullet_count": len(bullet_candidates),
        "bullets_without_metrics": no_metric_count,
        "recommendations": recommendations,
    }


# ---------------- Skill gap analysis ----------------
# Priority is a transparent rule-based grouping. It is not inferred from a
# specific employer's ranking unless the job description explicitly says so.
SKILL_GAP_GUIDANCE = {
    "Python": ("High", "Core programming language frequently used in software, automation and data roles.", "Practice Python fundamentals, functions, OOP, file handling and small automation projects.", "Python Official Tutorial"),
    "Java": ("High", "Core programming language used in backend and enterprise development.", "Revise OOP, collections, exception handling, JVM basics and build a small REST service.", "Dev.java Learning"),
    "JavaScript": ("High", "Core language for browser-based application development.", "Learn modern JavaScript, DOM, async/await, modules and build an interactive web app.", "MDN JavaScript Guide"),
    "SQL": ("High", "Core skill for querying and managing relational data.", "Practice SELECT, JOIN, GROUP BY, subqueries, indexes and basic database design.", "SQLBolt"),
    "Data Structures": ("High", "Foundational skill for problem solving and technical interviews.", "Study arrays, strings, linked lists, stacks, queues, trees, graphs and hashing; solve practice problems.", "VisuAlgo"),
    "Algorithms": ("High", "Supports efficient problem solving and performance-aware software.", "Practice searching, sorting, recursion, greedy methods, dynamic programming and complexity analysis.", "CP-Algorithms"),
    "Machine Learning": ("High", "Core capability for roles involving predictive models and data-driven systems.", "Study supervised learning, model evaluation, feature engineering and implement baseline models.", "Google Machine Learning Crash Course"),
    "Deep Learning": ("Medium", "Useful for neural-network-based applications and advanced ML tasks.", "Learn neural-network fundamentals, backpropagation, regularization and train a small model.", "Dive into Deep Learning"),
    "NLP": ("Medium", "Relevant to text-processing and language-model applications.", "Study tokenization, embeddings, text classification and transformer basics; build a text project.", "Hugging Face NLP Course"),
    "React": ("Medium", "Common frontend library for component-based interfaces.", "Learn components, props, state, hooks, routing and API integration by building a dashboard.", "React Learn"),
    "Node.js": ("Medium", "Useful for JavaScript backend services and APIs.", "Learn asynchronous JavaScript, Express, routing, middleware and REST API design.", "Node.js Learn"),
    "Flask": ("Medium", "Useful for lightweight Python web applications and APIs.", "Practice routing, templates, request handling, validation and deployment.", "Flask Documentation"),
    "Django": ("Medium", "Useful for full-featured Python web applications.", "Learn models, views, templates, forms, authentication and ORM.", "Django Tutorial"),
    "Docker": ("Medium", "Supports reproducible application packaging and deployment.", "Learn images, containers, Dockerfiles, volumes and Compose; containerize a small app.", "Docker Get Started"),
    "AWS": ("Medium", "Cloud platform knowledge can support deployment and infrastructure tasks.", "Learn IAM, compute, storage, networking and deploy a small application.", "AWS Skill Builder"),
    "Azure": ("Medium", "Cloud platform knowledge can support Microsoft-oriented infrastructure and deployment.", "Study resource groups, identity, compute, storage and basic deployment.", "Microsoft Learn"),
    "Google Cloud": ("Medium", "Cloud platform knowledge can support application hosting and data services.", "Learn projects, IAM, compute, storage and deploy a small service.", "Google Cloud Skills Boost"),
    "Linux": ("Medium", "Useful for development environments, servers and troubleshooting.", "Practice filesystem navigation, permissions, processes, package management and shell commands.", "Linux Journey"),
    "Networking": ("Medium", "Foundational knowledge for systems, infrastructure and security roles.", "Study TCP/IP, DNS, HTTP, routing, ports and use packet inspection exercises.", "Cisco Networking Basics"),
    "Cybersecurity": ("High", "Core domain knowledge for security-focused job descriptions.", "Study security fundamentals, threat modeling, access control, common vulnerabilities and safe lab practice.", "OWASP Learning"),
    "Wireshark": ("Medium", "Supports packet-level network troubleshooting and analysis.", "Capture traffic in a lab and practice filters, TCP handshakes, DNS and HTTP analysis.", "Wireshark User's Guide"),
    "Nmap": ("Medium", "Supports network discovery and service inventory in authorized environments.", "Learn host discovery, service/version detection and safe scanning in your own lab.", "Nmap Reference Guide"),
    "Penetration Testing": ("High", "A core methodology for roles explicitly focused on authorized security testing.", "Learn scoping, reconnaissance, vulnerability validation, reporting and remediation in legal labs.", "OWASP Web Security Testing Guide"),
    "Communication": ("Low", "Helps explain technical work and collaborate with teams.", "Practice concise project explanations, documentation and structured technical presentations.", "Google Technical Writing Courses"),
    "Teamwork": ("Low", "Supports collaboration across project and delivery teams.", "Contribute to a shared project, use version control and document your contribution clearly.", "GitHub Skills"),
    "Problem Solving": ("Medium", "Supports structured analysis of unfamiliar technical problems.", "Break problems into smaller parts, state assumptions, compare approaches and test edge cases.", "HackerRank Practice"),
}

def analyze_skill_gaps(missing_skills):
    """Return explainable learning guidance for skills not detected in the resume."""
    gaps = []
    for skill in sorted(set(missing_skills or []), key=str.lower):
        priority, reason, action, resource = SKILL_GAP_GUIDANCE.get(
            skill,
            ("Medium",
             "This skill appears in the job description but was not detected in the resume text.",
             f"Review the fundamentals of {skill}, complete a small practical exercise, and document any genuine project or coursework experience.",
             f"Search for an official {skill} documentation or beginner learning path.")
        )
        gaps.append({
            "skill": skill,
            "priority": priority,
            "reason": reason,
            "learning_action": action,
            "resource": resource,
        })
    order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(gaps, key=lambda item: (order[item["priority"]], item["skill"].lower()))


# ---------------- Indicative job-role recommendations ----------------
# Static role descriptions are comparison references, not live vacancies.
ROLE_PROFILES = [
    {"role": "Python Developer", "description": "Develop Python applications, scripts, APIs and backend services. Work with Python programming, debugging, object-oriented programming, Git, databases, testing and software development practices.", "skills": ["Python", "SQL", "Git", "Flask", "Django", "REST API", "Data Structures", "Algorithms"]},
    {"role": "Backend Developer", "description": "Build server-side applications, REST APIs, authentication, database integrations and scalable backend services using programming languages, frameworks, SQL and software engineering.", "skills": ["Python", "Java", "Node.js", "SQL", "REST API", "Docker", "Git"]},
    {"role": "Frontend Developer", "description": "Create responsive user interfaces and web applications using HTML, CSS, JavaScript, React, accessibility, browser technologies and frontend development practices.", "skills": ["HTML", "CSS", "JavaScript", "TypeScript", "React", "Git"]},
    {"role": "Full Stack Developer", "description": "Develop complete web applications across frontend and backend, including HTML, CSS, JavaScript, React, Node.js, APIs, databases and deployment.", "skills": ["HTML", "CSS", "JavaScript", "React", "Node.js", "SQL", "MongoDB", "REST API"]},
    {"role": "Data Analyst", "description": "Analyze datasets, clean and transform data, write SQL queries, use spreadsheets, Python, statistics, dashboards and data visualization to communicate insights.", "skills": ["SQL", "Python", "Excel", "Power BI", "Tableau", "Pandas", "Statistics"]},
    {"role": "Data Scientist", "description": "Apply statistics, programming, data processing and machine learning to explore data, build predictive models, evaluate experiments and communicate findings.", "skills": ["Python", "SQL", "Statistics", "Pandas", "NumPy", "Scikit-learn", "Machine Learning"]},
    {"role": "Machine Learning Engineer", "description": "Build, train, evaluate and deploy machine learning models and data pipelines using Python, machine learning, deep learning frameworks, APIs and software engineering.", "skills": ["Python", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Scikit-learn", "Docker"]},
    {"role": "DevOps Engineer", "description": "Automate software delivery, manage CI/CD pipelines, containers, infrastructure, Linux systems, cloud platforms, monitoring and deployment workflows.", "skills": ["Linux", "Docker", "Kubernetes", "AWS", "Azure", "Git", "Bash"]},
    {"role": "Cloud Engineer", "description": "Design, deploy and maintain cloud infrastructure, networking, identity, storage, Linux workloads, automation and cloud services on AWS, Azure or Google Cloud.", "skills": ["AWS", "Azure", "Google Cloud", "Linux", "Networking", "Docker", "Python"]},
    {"role": "Cybersecurity Analyst", "description": "Monitor security events, investigate incidents, assess vulnerabilities, analyze network traffic, support threat hunting and apply security controls and incident response.", "skills": ["Networking", "Linux", "Wireshark", "Nmap", "SIEM", "Incident Response", "Vulnerability Assessment", "Threat Intelligence"]},
    {"role": "Network Engineer", "description": "Configure, troubleshoot and maintain computer networks, TCP/IP, routing concepts, DNS, network services, firewalls and network monitoring tools.", "skills": ["Networking", "TCP/IP", "DNS", "HTTP", "Linux", "Wireshark", "Firewall"]},
    {"role": "QA / Test Engineer", "description": "Test software applications, design test cases, identify and report defects, validate APIs, perform regression testing and support software quality assurance.", "skills": ["Python", "Java", "SQL", "Git", "REST API", "Problem Solving"]},
    {"role": "Database Developer", "description": "Design and maintain relational databases, write SQL queries, develop data models, optimize queries and work with database systems and application integrations.", "skills": ["SQL", "MySQL", "PostgreSQL", "MongoDB", "Python"]},
    {"role": "NLP Engineer", "description": "Develop natural language processing systems for text classification, information extraction, language understanding and text analytics using Python and machine learning frameworks.", "skills": ["Python", "NLP", "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow"]},
]

def recommend_job_roles(resume_text, model, similarity_fn, top_n=5):
    """Rank static role profiles by embedding similarity; scores are indicative only."""
    if not resume_text or not resume_text.strip():
        return []
    descriptions = [item["description"] for item in ROLE_PROFILES]
    embeddings = model.encode([resume_text] + descriptions, convert_to_tensor=True)
    resume_embedding = embeddings[0]
    resume_skills = set(extract_skills(resume_text))
    ranked = []
    for index, profile in enumerate(ROLE_PROFILES, start=1):
        score = float(similarity_fn(resume_embedding, embeddings[index]).item())
        role_skills = profile["skills"]
        evidence = [skill for skill in role_skills if skill in resume_skills]
        ranked.append({
            "role": profile["role"],
            "similarity": round(max(0.0, min(1.0, score)) * 100, 1),
            "matched_skills": evidence[:6],
            "profile_skills": role_skills,
        })
    return sorted(ranked, key=lambda item: item["similarity"], reverse=True)[:max(1, int(top_n))]


def calculate_weighted_skill_coverage(matched_required, missing_required,
                                      matched_preferred=None, missing_preferred=None,
                                      required_weight=3, preferred_weight=1):
    """Return transparent weighted coverage; does not alter semantic similarity.

    Required skills receive 3 points and preferred skills receive 1 point by default.
    The score is normalized against the maximum possible points for the supplied profile.
    """
    matched_required = list(dict.fromkeys(matched_required or []))
    missing_required = list(dict.fromkeys(missing_required or []))
    matched_preferred = list(dict.fromkeys(matched_preferred or []))
    missing_preferred = list(dict.fromkeys(missing_preferred or []))

    # If a skill appears in both sets, required classification takes precedence.
    required_keys = {str(x).casefold() for x in matched_required + missing_required}
    matched_preferred = [x for x in matched_preferred if str(x).casefold() not in required_keys]
    missing_preferred = [x for x in missing_preferred if str(x).casefold() not in required_keys]

    required_total = len(matched_required) + len(missing_required)
    preferred_total = len(matched_preferred) + len(missing_preferred)
    earned = len(matched_required) * required_weight + len(matched_preferred) * preferred_weight
    possible = required_total * required_weight + preferred_total * preferred_weight
    weighted_score = round((earned / possible) * 100, 1) if possible else None
    required_score = round((len(matched_required) / required_total) * 100, 1) if required_total else None
    preferred_score = round((len(matched_preferred) / preferred_total) * 100, 1) if preferred_total else None

    breakdown = []
    for skill in matched_required:
        breakdown.append({"skill": skill, "category": "Required", "status": "Matched", "weight": required_weight, "earned": required_weight})
    for skill in missing_required:
        breakdown.append({"skill": skill, "category": "Required", "status": "Missing", "weight": required_weight, "earned": 0})
    for skill in matched_preferred:
        breakdown.append({"skill": skill, "category": "Preferred", "status": "Matched", "weight": preferred_weight, "earned": preferred_weight})
    for skill in missing_preferred:
        breakdown.append({"skill": skill, "category": "Preferred", "status": "Missing", "weight": preferred_weight, "earned": 0})

    return {
        "weighted_skill_coverage": weighted_score,
        "required_skill_coverage": required_score,
        "preferred_skill_coverage": preferred_score,
        "earned_points": earned, "possible_points": possible,
        "required_weight": required_weight, "preferred_weight": preferred_weight,
        "matched_required_count": len(matched_required),
        "missing_required_count": len(missing_required),
        "matched_preferred_count": len(matched_preferred),
        "missing_preferred_count": len(missing_preferred),
        "missing_critical_skills": missing_required,
        "breakdown": breakdown,
        "formula": f"(matched required × {required_weight} + matched preferred × {preferred_weight}) / (all required × {required_weight} + all preferred × {preferred_weight}) × 100",
        "disclaimer": "This is a transparent rule-based skill coverage indicator, not a hiring probability or validated ATS score. Skill categories and weights are configurable assumptions."
    }
