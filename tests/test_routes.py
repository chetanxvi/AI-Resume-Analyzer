import io
import fitz


def make_pdf(text):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


RESUME_TEXT = """ALEX SAMPLE\nEmail: alex.sample@example.com\nPhone: +91 9876543210\nEDUCATION\nB.Tech Computer Science, Example University\nSKILLS\nPython, Flask, SQL, Linux, Networking\nPROJECTS\nBuilt a web application using Python and Flask.\nEXPERIENCE\nSoftware Intern, Example Company\nDeveloped REST APIs and tested database queries. Collaborated with a small development team, documented features, resolved defects, used Git for version control, and completed academic coursework in data structures, operating systems and database management systems.\n"""


def test_analyze_rejects_missing_resume(client):
    response = client.post("/analyze", data={"job_description": "Python developer"})
    assert response.status_code == 400
    assert b"upload your resume" in response.data.lower()


def test_analyze_rejects_missing_job_description_and_role(client):
    response = client.post("/analyze", data={"resume": (io.BytesIO(make_pdf(RESUME_TEXT)), "resume.pdf")}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert b"job description or a job role title" in response.data.lower()


def test_analyze_rejects_url_file(client):
    response = client.post("/analyze", data={
        "resume": (io.BytesIO(b"[InternetShortcut]"), "resume.url"),
        "job_description": "Python developer with Flask experience"
    }, content_type="multipart/form-data")
    assert response.status_code == 400
    assert b"unsupported file type" in response.data.lower()


def test_analyze_rejects_non_resume_pdf(client):
    ordinary = "Annual report business results market revenue operations. " * 15
    response = client.post("/analyze", data={
        "resume": (io.BytesIO(make_pdf(ordinary)), "annual-report.pdf"),
        "job_description": "Python developer with Flask experience"
    }, content_type="multipart/form-data")
    assert response.status_code == 400
    assert (
    b"does not appear" in response.data.lower()
    or b"too little readable text" in response.data.lower()
    or b"doesn't appear to be a resume" in response.data.lower()
)


def test_analyze_rejects_pdf_with_no_extractable_text(client):
    response = client.post("/analyze", data={
        "resume": (io.BytesIO(make_pdf("")), "scanned-resume.pdf"),
        "job_description": "Python developer with Flask experience"
    }, content_type="multipart/form-data")
    assert response.status_code == 400
    assert b"no selectable text" in response.data.lower()
