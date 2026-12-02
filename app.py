import logging
import os

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix

from trust_score import compute_trust_score

app = Flask(__name__)

# ---------- Security settings ----------
# Render sits behind a proxy, so trust one X-Forwarded-For hop (needed for correct rate-limit IPs)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)

# Reject uploads / request bodies bigger than 5 MB
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

MAX_TEXT_CHARS = 20000   # longest posting we analyse
MAX_PDF_PAGES = 20       # stops huge PDFs from eating memory

# Only these websites may call the API. Add more with the ALLOWED_ORIGINS env var (comma separated).
DEFAULT_ORIGINS = "https://fake-job-posting-detection-system.vercel.app,http://localhost:3000"
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
CORS(app, origins=ALLOWED_ORIGINS, methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type"])

limiter = Limiter(get_remote_address, app=app, storage_uri="memory://")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fakejob")


@app.after_request
def add_security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Cache-Control"] = "no-store"
    return resp


def extract_text_from_file(file):
    """Read text from an uploaded TXT, PDF or DOCX file."""
    name = (file.filename or "").lower()

    if name.endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(file)
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDF is too long (max {MAX_PDF_PAGES} pages).")
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if name.endswith(".docx"):
        from docx import Document
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError("Unsupported file type. Please use PDF, DOCX or TXT.")


@app.route("/")
def home():
    return jsonify({"service": "Fake Job Detection API", "status": "ok"})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
@limiter.limit("10 per minute;100 per day")
def predict():
    try:
        # Case 1: file upload (form data)
        if "file" in request.files:
            text = extract_text_from_file(request.files["file"])
            data = {}
        # Case 2: pasted text (JSON)
        else:
            data = request.get_json(silent=True) or {}
            text = data.get("text", "")

        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "No text found in the posting."}), 400

        text = text[:MAX_TEXT_CHARS]

        # Fields not sent stay None, so they are not flagged as "missing"
        result = compute_trust_score(
            text=text,
            has_company_logo=data.get("has_company_logo"),
            has_questions=data.get("has_questions"),
            salary_range=data.get("salary_range"),
            company_profile=data.get("company_profile"),
            required_education=data.get("required_education"),
            industry=data.get("industry"),
        )

        # Convert numpy types to plain Python so JSON always works
        result["ml_score"] = float(result["ml_score"])
        result["flag_score"] = float(result["flag_score"])
        result["final_score"] = float(result["final_score"])

        return jsonify(result)

    except ValueError as e:
        # Our own friendly validation messages (bad file type, too many pages...)
        return jsonify({"error": str(e)}), 400
    except Exception:
        # Never leak internal details to the user; keep them in the server log
        log.exception("predict failed")
        return jsonify({"error": "Could not analyse this posting. Please try a different file or text."}), 500


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "File is too large. Maximum size is 5 MB."}), 413


@app.errorhandler(429)
def rate_limited(_e):
    return jsonify({"error": "Too many requests. Please wait a minute and try again."}), 429


@app.errorhandler(404)
def not_found(_e):
    return jsonify({"error": "Not found."}), 404


@app.errorhandler(405)
def bad_method(_e):
    return jsonify({"error": "Method not allowed."}), 405


if __name__ == "__main__":
    # debug stays off: the Werkzeug debugger lets anyone run code on your server
    app.run(debug=False, port=5000)