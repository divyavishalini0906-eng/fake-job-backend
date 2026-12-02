import joblib
import re

model = joblib.load('fake_job_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# (regex, message, points, critical)
TEXT_RULES = [
    (r"(registration|security|processing|training|joining|application|kit|laptop)\s*(fee|fees|deposit|charges?)|pay\s+(rs|rupees|₹|inr|a fee|to confirm)|refundable deposit|send money|payment (is )?required",
     "Asks for a fee or payment", 35, True),
    (r"bank (details|account)|account number|\botp\b|aadhaar|aadhar|pan card|credit card|debit card|card number|\bcvv\b|\bupi\b pin",
     "Asks for bank or sensitive personal details", 35, True),
    (r"(whatsapp|telegram|signal)\s*(only|number|no\.?|us|me|group|chat)|contact (us )?(on|via|through) (whatsapp|telegram)|message (us )?on (whatsapp|telegram)",
     "Moves communication to WhatsApp/Telegram", 20, False),
    (r"earn[^.]{0,40}(daily|per day|a day|weekly|per week)|guaranteed (income|salary|job|placement)|easy money|get rich|unlimited (income|earning)",
     "Unrealistic or guaranteed earnings", 20, False),
    (r"urgent(ly)? hiring|limited (seats|slots|vacancies)|apply now|hurry|immediate joining|last chance|only few (seats|slots)",
     "Pressure or urgency language", 10, False),
    (r"no interview|direct (selection|joining)|selected without interview|instant (selection|joining|offer)",
     "Hiring without a proper interview", 15, False),
    (r"no experience (needed|required)|without (any )?experience|no qualification",
     "No experience or qualification required", 8, False),
    (r"@(gmail|yahoo|hotmail|outlook|rediffmail)\.com",
     "Contact uses a free email address", 10, False),
    (r"work from home[^.]{0,60}(earn|income|daily)|data entry[^.]{0,40}(earn|daily)|typing job|copy paste job|like and subscribe",
     "Common work-from-home scam pattern", 15, False),
]


def text_red_flags(text):
    """Find scam wording in the raw posting text.
    Also returns the exact phrase that triggered each flag (evidence)."""
    raw = text.lower()
    flags, evidence, points, critical = [], [], 0, False
    for pattern, message, pts, is_critical in TEXT_RULES:
        m = re.search(pattern, raw)
        if m:
            flags.append(message)
            evidence.append({"flag": message, "match": m.group(0).strip()[:80]})
            points += pts
            critical = critical or is_critical
    return flags, min(points, 100), critical, evidence


def explain_words(vector, top_n=6):
    """Explainable AI: which words pushed the ML score up (risky) or down (safe).
    For Logistic Regression: contribution = tfidf value x model coefficient."""
    try:
        coefs = model.coef_[0]
        names = vectorizer.get_feature_names_out()
        row = vector.tocoo()
        contribs = [(names[j], float(v) * float(coefs[j])) for j, v in zip(row.col, row.data)]
        risky = sorted([c for c in contribs if c[1] > 0], key=lambda c: -c[1])[:top_n]
        safe = sorted([c for c in contribs if c[1] < 0], key=lambda c: c[1])[:top_n]
        return (
            [{"word": w, "weight": round(c, 4)} for w, c in risky],
            [{"word": w, "weight": round(abs(c), 4)} for w, c in safe],
        )
    except Exception:
        # If the model has no coefficients, just skip the explanation
        return [], []


def compute_trust_score(text,
                        has_company_logo=None,
                        has_questions=None,
                        salary_range=None,
                        company_profile=None,
                        required_education=None,
                        industry=None):

    clean = clean_text(text)
    vector = vectorizer.transform([clean])
    ml_probability = model.predict_proba(vector)[0][1]
    ml_score = ml_probability * 100

    # 1) Flags from the wording of the posting (always run)
    red_flags, flag_score, critical, evidence = text_red_flags(text)
    top_risky, top_safe = explain_words(vector)

    # 2) Missing-field flags (only for fields that were actually provided)
    structured = any(v is not None for v in (
        has_company_logo, has_questions, salary_range,
        company_profile, required_education, industry))

    if structured:
        extra = 0
        if has_company_logo == 0:
            red_flags.append("No company logo"); extra += 15
        if salary_range is not None and not str(salary_range).strip():
            red_flags.append("No salary range provided"); extra += 15
        if has_questions == 0:
            red_flags.append("No screening questions"); extra += 10
        if company_profile is not None and not str(company_profile).strip():
            red_flags.append("Missing company profile"); extra += 15
        if required_education is not None and not str(required_education).strip():
            red_flags.append("Missing required education info"); extra += 10
        if industry is not None and not str(industry).strip():
            red_flags.append("Missing industry info"); extra += 10
        flag_score = min(flag_score + extra, 100)
        final_score = (0.7 * ml_score) + (0.3 * flag_score)
    else:
        # Pasted text: give wording flags more weight than the dataset model
        final_score = (0.5 * ml_score) + (0.5 * flag_score)

    # A request for money or bank details is always serious
    if critical:
        final_score = max(final_score, 75)

    final_score = round(final_score, 2)

    if final_score < 40:
        label = "Low Risk"
    elif final_score < 70:
        label = "Medium Risk"
    else:
        label = "High Risk"

    return {
        "ml_score": round(ml_score, 2),
        "flag_score": flag_score,
        "final_score": final_score,
        "label": label,
        "red_flags": red_flags,
        "evidence": evidence,
        "top_risky_words": top_risky,
        "top_safe_words": top_safe
    }


if __name__ == "__main__":
    scam = "URGENT HIRING Work from home earn 5000 rupees daily no experience needed apply now limited seats send bank details to confirm"
    real = "IT Trainer (Full-Time / Part-Time): Deliver classroom, online, or corporate sessions on Java, Python, Cloud, DevOps, or Data Science; prepare course materials and mentor learners. Pays around Rs 15,000-40,000/month."
    print(compute_trust_score(scam))
    print(compute_trust_score(real))