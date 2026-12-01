from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from trust_score import compute_trust_score

app = Flask(__name__)
CORS(app)  # lets the React page on port 3000 call this server


def extract_text_from_file(file):
    """Read text from an uploaded TXT, PDF or DOCX file."""
    name = (file.filename or "").lower()

    if name.endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(file)
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if name.endswith(".docx"):
        from docx import Document
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError("Unsupported file type. Please use PDF, DOCX or TXT.")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Case 1: file upload (form data)
        if "file" in request.files:
            text = extract_text_from_file(request.files["file"])
            data = {}
        # Case 2: pasted text (JSON)
        else:
            data = request.get_json(silent=True) or {}
            text = data.get('text', '')

        if not text.strip():
            return jsonify({"error": "No text found in the posting."}), 400

        # Fields not sent stay None, so they are not flagged as "missing"
        result = compute_trust_score(
            text=text,
            has_company_logo=data.get('has_company_logo'),
            has_questions=data.get('has_questions'),
            salary_range=data.get('salary_range'),
            company_profile=data.get('company_profile'),
            required_education=data.get('required_education'),
            industry=data.get('industry')
        )

        # Convert numpy types to plain Python so JSON always works
        result["ml_score"] = float(result["ml_score"])
        result["flag_score"] = float(result["flag_score"])
        result["final_score"] = float(result["final_score"])

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)