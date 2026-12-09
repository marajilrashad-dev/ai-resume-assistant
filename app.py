import json
import os
import re

import pdfplumber
import streamlit as st
from docx import Document
from groq import Groq

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODELS = {
    "Llama 3.1 8B Instant (free, fastest, highest limits)": "llama-3.1-8b-instant",
    "Llama 3.3 70B Versatile (free, better quality)": "llama-3.3-70b-versatile",
}
MAX_CHARS = 12000  # keep prompts a reasonable size

st.set_page_config(page_title="AI Resume Assistant", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        pages = []
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return "\n".join(pages).strip()
    if name.endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs).strip()
    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore").strip()
    return ""


# ---------------------------------------------------------------------------
# Rule-based checks (no LLM needed)
# ---------------------------------------------------------------------------
SECTIONS = {
    "Education": r"\beducation\b",
    "Experience": r"\b(experience|employment|work history)\b",
    "Skills": r"\bskills?\b",
    "Projects": r"\bprojects?\b",
    "Summary/Objective": r"\b(summary|objective|profile|about me)\b",
    "Certifications": r"\bcertifications?\b",
}


def rule_checks(text: str) -> dict:
    lower = text.lower()
    words = len(text.split())
    return {
        "email": bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)),
        "phone": bool(re.search(r"(\+?\d[\d\s().-]{8,}\d)", text)),
        "linkedin": "linkedin.com" in lower,
        "github": "github.com" in lower,
        "word_count": words,
        "sections": {k: bool(re.search(p, lower)) for k, p in SECTIONS.items()},
    }


# ---------------------------------------------------------------------------
# LLM analysis
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert resume reviewer and ATS specialist.
Analyze the resume and respond with ONLY a valid JSON object, no extra text, using exactly this schema:
{
  "overall_score": <integer 0-100>,
  "scores": {
    "structure": <0-100>,
    "clarity": <0-100>,
    "impact": <0-100>,
    "ats_friendliness": <0-100>
  },
  "summary": "<2-3 sentence overall assessment>",
  "strengths": ["..."],
  "weaknesses": ["..."],
  "missing_keywords": ["..."],
  "rewritten_bullets": [
    {"original": "...", "improved": "..."}
  ],
  "action_items": ["..."]
}
Rules: be honest and specific. Pick 3-5 weak bullets for rewriting; improved versions must start with
a strong action verb and, where the original allows, include measurable results. NEVER invent facts,
numbers, or employers - if a number is missing, use a placeholder like [X%].
If a job description is provided, "missing_keywords" must list skills/keywords from it that the resume lacks,
and the scores should reflect fit for that role. Otherwise list commonly expected keywords for the candidate's field."""


def get_client() -> Groq | None:
    key = st.session_state.get("api_key") or os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    return Groq(api_key=key) if key else None


def analyze_resume(client: Groq, resume: str, job_desc: str, model: str) -> dict:
    user_msg = f"RESUME:\n{resume[:MAX_CHARS]}"
    if job_desc.strip():
        user_msg += f"\n\nJOB DESCRIPTION:\n{job_desc[:MAX_CHARS]}"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📄 AI Resume Assistant")
st.caption("Upload your resume, optionally add a job description, and get a score plus improvements.")

with st.sidebar:
    st.header("Settings")
    st.text_input(
        "Groq API key",
        type="password",
        key="api_key",
        help="Or set GROQ_API_KEY as an environment variable / Streamlit secret.",
    )
    model_label = st.selectbox("Model", list(MODELS.keys()))
    st.info("🔒 Your resume is processed in memory and is not stored by this app.")

col_left, col_right = st.columns(2)
with col_left:
    uploaded = st.file_uploader("Upload resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
with col_right:
    job_desc = st.text_area("Job description (optional)", height=180)

if st.button("Analyze resume", type="primary", disabled=uploaded is None):
    client = get_client()
    if client is None:
        st.error("Please add your Groq API key in the sidebar.")
        st.stop()

    with st.spinner("Reading resume..."):
        text = extract_text(uploaded)

    if len(text) < 100:
        st.error(
            "Could not read enough text. If this is a scanned/image PDF, "
            "OCR is needed (not included in this version)."
        )
        st.stop()

    checks = rule_checks(text)

    with st.spinner("Analyzing with AI..."):
        try:
            result = analyze_resume(client, text, job_desc, MODELS[model_label])
        except json.JSONDecodeError:
            st.error("The AI returned an invalid response. Please try again.")
            st.stop()
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    # ---- Scores ----
    st.subheader("Scores")
    scores = result.get("scores", {})
    c = st.columns(5)
    c[0].metric("Overall", f"{result.get('overall_score', 0)}/100")
    c[1].metric("Structure", scores.get("structure", 0))
    c[2].metric("Clarity", scores.get("clarity", 0))
    c[3].metric("Impact", scores.get("impact", 0))
    c[4].metric("ATS", scores.get("ats_friendliness", 0))
    st.progress(min(max(int(result.get("overall_score", 0)), 0), 100) / 100)
    st.write(result.get("summary", ""))

    # ---- Strengths / weaknesses ----
    left, right = st.columns(2)
    with left:
        st.subheader("✅ Strengths")
        for s in result.get("strengths", []):
            st.markdown(f"- {s}")
    with right:
        st.subheader("⚠️ Weaknesses")
        for w in result.get("weaknesses", []):
            st.markdown(f"- {w}")

    # ---- Keywords ----
    st.subheader("🔑 Missing keywords")
    kws = result.get("missing_keywords", [])
    st.write(", ".join(f"`{k}`" for k in kws) if kws else "None found.")

    # ---- Rewrites ----
    st.subheader("✍️ Suggested bullet rewrites")
    for item in result.get("rewritten_bullets", []):
        with st.expander(item.get("original", "")[:90] + "..."):
            st.markdown(f"**Original:** {item.get('original', '')}")
            st.markdown(f"**Improved:** {item.get('improved', '')}")

    # ---- Action items ----
    st.subheader("📝 Action items")
    for a in result.get("action_items", []):
        st.markdown(f"- {a}")

    # ---- Rule-based ATS checks ----
    st.subheader("🤖 Automatic ATS checks")
    cols = st.columns(4)
    cols[0].metric("Email found", "Yes" if checks["email"] else "No")
    cols[1].metric("Phone found", "Yes" if checks["phone"] else "No")
    cols[2].metric("LinkedIn", "Yes" if checks["linkedin"] else "No")
    cols[3].metric("GitHub", "Yes" if checks["github"] else "No")

    wc = checks["word_count"]
    if wc < 250:
        st.warning(f"Only {wc} words, which is quite short.")
    elif wc > 900:
        st.warning(f"{wc} words, which is long. Aim for 1 page (fresh grads) or 2 pages max.")
    else:
        st.success(f"Length looks good ({wc} words).")

    missing = [s for s, ok in checks["sections"].items() if not ok]
    if missing:
        st.warning("Sections not detected: " + ", ".join(missing))
    else:
        st.success("All common sections detected.")

    with st.expander("Extracted resume text"):
        st.text(text)
