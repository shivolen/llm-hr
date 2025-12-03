import io

import pdfplumber
from docx import Document
import streamlit as st
from pipeline import process_raw_text


st.set_page_config(page_title="HR Multilingual IE Demo", layout="wide")

st.title("HR Multilingual Information Extraction")
st.write(
    "Upload an HR document (e.g., onboarding form, email, resume) in English or another language. "
    "Supported formats: plain text (.txt), PDF (.pdf), and Word documents (.docx). "
    "The app will detect language, translate to English if needed, and extract key fields."
)


LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese",
    "ko": "Korean",
}


def language_label(code: str | None) -> str:
    if not code:
        return "Unknown"
    code_norm = code.lower()
    name = LANGUAGE_NAMES.get(code_norm, "Unknown")
    return f"{code} ({name})"


def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_chunks = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_chunks.append(page_text)
    return "\n".join(text_chunks).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text]
    return "\n".join(paragraphs).strip()


uploaded_file = st.file_uploader("Upload a document", type=["txt", "pdf", "docx"])

if uploaded_file is not None:
    raw_bytes = uploaded_file.read()
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        text = extract_text_from_pdf(raw_bytes)
        if not text:
            st.error("No text could be extracted from this PDF (it may be scanned images only).")
            st.stop()
    elif filename.endswith(".docx"):
        text = extract_text_from_docx(raw_bytes)
        if not text:
            st.error("No text could be extracted from this Word document.")
            st.stop()
    else:
        try:
            text = raw_bytes.decode("utf-8")
        except Exception:
            text = raw_bytes.decode("latin-1", errors="ignore")

    with st.spinner("Processing document... (models may take a bit to load the first time)"):
        result = process_raw_text(text, filename=uploaded_file.name)

    st.subheader("Detected / Translated Text")
    detected_code = result.get("language_detected")
    translated_to_code = result.get("translated_to")
    st.write(f"**Language detected**: `{language_label(detected_code)}`")
    if translated_to_code:
        st.write(f"**Translated to**: `{language_label(translated_to_code)}`")
    else:
        st.write("**Translated to**: `No translation (already in target language or unknown)`")
    st.text_area("Text used for extraction", value=result.get("translated_text", ""), height=200)

    st.subheader("Extracted Fields")
    fields = result.get("fields", {})
    if fields:
        for key, info in fields.items():
            st.markdown(f"- **{key}**: `{info.get('value')}` (confidence: {info.get('confidence')})")
    else:
        st.write("No structured fields extracted.")

    with st.expander("Raw NER entities"):
        st.json(result.get("ner_entities", []))

