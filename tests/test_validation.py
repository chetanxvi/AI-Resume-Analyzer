import io
import fitz


def make_pdf(text=""):
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


RESUME_TEXT = """ALEX SAMPLE\nEmail: alex.sample@example.com\nPhone: +91 9876543210\nEDUCATION\nB.Tech Computer Science, Example University\nSKILLS\nPython, Flask, SQL, Linux, Networking\nPROJECTS\nBuilt a web application using Python and Flask.\nEXPERIENCE\nSoftware Intern, Example Company\nDeveloped REST APIs and tested database queries. Collaborated with a small development team, documented features, resolved defects, used Git for version control, and completed academic coursework in data structures, operating systems and database management systems.\n"""


def test_allowed_file_accepts_pdf_only(module):
    assert module.allowed_file("resume.pdf") is True
    assert module.allowed_file("resume.PDF") is True
    assert module.allowed_file("shortcut.url") is False
    assert module.allowed_file("resume.docx") is False
    assert module.allowed_file("resume") is False


def test_rejects_non_pdf_bytes_even_if_named_pdf(module):
    from werkzeug.datastructures import FileStorage
    upload = FileStorage(stream=io.BytesIO(b"This is not a PDF"), filename="fake.pdf")
    try:
        module.extract_uploaded_pdf_text(upload)
        assert False, "Expected invalid PDF to be rejected"
    except ValueError as exc:
        assert "not a valid PDF" in str(exc)


def test_rejects_empty_pdf_text(module):
    from werkzeug.datastructures import FileStorage
    upload = FileStorage(stream=io.BytesIO(make_pdf("")), filename="empty.pdf")
    text = module.extract_uploaded_pdf_text(upload)
    assert text == ""


def test_resume_structure_accepts_resume_like_text(module):
    valid, message = module.validate_resume_content(RESUME_TEXT)
    assert valid is True
    assert message == ""


def test_resume_structure_rejects_ordinary_document(module):
    ordinary = """Annual Report\nThis document describes quarterly business performance, revenue, operations, market conditions and financial results. """ * 5
    valid, message = module.validate_resume_content(ordinary)
    assert valid is False
    assert "does not appear" in message


def test_resume_structure_rejects_very_short_text(module):
    valid, message = module.validate_resume_content("Name Alex. Skills Python.")
    assert valid is False
    assert "too little readable text" in message


def test_resume_pdf_text_extraction(module):
    from werkzeug.datastructures import FileStorage
    upload = FileStorage(stream=io.BytesIO(make_pdf(RESUME_TEXT)), filename="resume.pdf")
    extracted = module.extract_uploaded_pdf_text(upload)
    assert "EDUCATION" in extracted
    assert "Python" in extracted
