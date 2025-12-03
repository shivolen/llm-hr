## HR Multilingual Information Extraction (LLM-HR)

FastAPI + Transformers + Streamlit project for extracting key HR information (name, email, phone, onboarding ID, dates, etc.) from **multilingual documents** (English, Hindi, Spanish, French, mixed text) in **.txt / .pdf / .docx** formats.

The backend uses translation and NER models to normalize everything to English, and the Streamlit UI makes it easy to demo and explore results.

---

### Features

- **Multilingual support**
  - Detects input language automatically.
  - Translates non‑English text to English before extraction.
  - Works well on English, Hindi, and other major languages (e.g., Spanish, French).

- **Information extraction**
  - Uses a transformer-based NER model (with regex fallbacks) to extract:
    - Name
    - Email
    - Phone number
    - Onboarding ID (`ONB-...`)
    - Date (start date)

- **Multiple document formats**
  - Plain text (`.txt`)
  - PDF (`.pdf`) via `pdfplumber` (best for non‑scanned PDFs)
  - Word documents (`.docx`) via `python-docx`

- **Two frontends**
  - **FastAPI** JSON API (`/process`, `/health`).
  - **Streamlit** web UI for interactive demos and file uploads.

- **Sample documents**
  - 5 sample HR onboarding snippets for quick demos:
    - `sample_en.txt` – English
    - `sample_hi.txt` – Hindi
    - `sample_es.txt` – Spanish
    - `sample_fr.txt` – French
    - `sample_mixed.txt` – Mixed languages

---

### Project structure

```text
llm_hr/
  app.py               # FastAPI app exposing /process and /health
  pipeline.py          # Core multilingual IE pipeline (detect, translate, NER, extract fields)
  streamlit_app.py     # Streamlit UI for uploading and visualizing results
  requirements.txt     # Python dependencies
  sample_docs/
    sample_en.txt
    sample_hi.txt
    sample_es.txt
    sample_fr.txt
    sample_mixed.txt
  venv/                # Local virtual environment (not committed if .gitignored)
```

---

### Getting started

#### 1. Clone the repo

```bash
git clone https://github.com/pranavjah/llm-hr.git
cd llm-hr
```

#### 2. Create and activate a virtual environment (recommended)

On Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell execution policy blocks activation, you can use:

```powershell
.\venv\Scripts\activate.bat
```

On macOS / Linux:

```bash
python -m venv venv
source venv/bin/activate
```

#### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> Note: First run will download transformer models (translation + NER) and PyTorch, which can take a few minutes.

---

### Running the FastAPI backend

From the project root (with venv activated):

```bash
python app.py
```

This starts Uvicorn on port `8000`:

- Health check: `http://127.0.0.1:8000/health`
- Interactive API docs (Swagger UI): `http://127.0.0.1:8000/docs`

#### API endpoints

- **GET `/health`**
  - Returns `{ "status": "ok" }` if the service is up.

- **POST `/process`**
  - Request: `multipart/form-data` with a file field named `file`.
    - Accepts text-like files (e.g., `.txt`, `.pdf`, `.docx`). Binary formats should be pre‑converted to text.
  - Response (example):

```json
{
  "document_id": "sample_en.txt",
  "language_detected": "en",
  "translated_to": null,
  "translated_text": "...",
  "fields": {
    "name": { "value": "Ravi Kumar", "confidence": 0.9 },
    "email": { "value": "ravi.kumar@example.com", "confidence": 0.99 },
    "phone": { "value": "+919876543210", "confidence": 0.95 },
    "onboarding_id": { "value": "ONB-2025-1345", "confidence": 0.98 },
    "date": { "value": "2025-07-01", "confidence": 0.9 }
  },
  "ner_entities": [
    { "entity_group": "PER", "word": "Ravi Kumar", "score": 0.99 },
    { "entity_group": "EMAIL", "word": "ravi.kumar@example.com", "score": 0.99 },
    ...
  ]
}
```

---

### Running the Streamlit demo UI

From the project root (with venv activated):

```bash
streamlit run streamlit_app.py
```

This opens a local web app (typically at `http://localhost:8501`) where you can:

- Upload `.txt`, `.pdf`, or `.docx` HR documents.
- See:
  - Detected language and translation target (e.g., `hi (Hindi)` → `en (English)`).
  - The normalized English text used for extraction.
  - Extracted key fields (name, email, phone, onboarding ID, date) with confidence scores.
  - Raw NER entities returned by the model.

#### Quick demo with sample docs

Use files from `sample_docs/`:

- `sample_en.txt` – English
- `sample_hi.txt` – Hindi
- `sample_es.txt` – Spanish
- `sample_fr.txt` – French
- `sample_mixed.txt` – Mixed languages (more realistic noisy input)

Upload each of them in the Streamlit UI to showcase:

- Language detection and translation.
- Consistent extraction across languages.
- Robustness to code‑mixed documents.

---

### How it works (high level)

- **Language detection**
  - Uses `langdetect` to guess the language code (e.g., `en`, `hi`, `es`).

- **Translation**
  - Uses a pretrained sequence‑to‑sequence model (`Helsinki-NLP/opus-mt-mul-en`) via `transformers` to translate to English when needed.
  - If the translation model cannot be loaded, the pipeline falls back gracefully to using the original text.

- **NER and field extraction**
  - Uses `dslim/bert-base-NER` for token classification (via `TokenClassificationPipeline`).
  - Normalizes entities and maps them into structured fields (name, email, phone, etc.).
  - Regex fallback is used when NER is unavailable or uncertain (especially for emails, phone numbers, IDs, dates).

---

### Tech stack

- **Backend**
  - Python, FastAPI, Uvicorn
  - Transformers (`Helsinki-NLP/opus-mt-mul-en`, `dslim/bert-base-NER`)
  - Langdetect, PyTorch

- **Frontend**
  - Streamlit (file uploads + visualization)

- **Document handling**
  - `pdfplumber` for PDF text extraction
  - `python-docx` for `.docx` extraction

---

### Possible next steps

- Add more HR-specific fields (address, department, manager, etc.).
- Swap in or fine‑tune a domain‑specific NER model for better accuracy on HR forms.
- Containerize with Docker for easier deployment.
- Add unit tests for `pipeline.py` and basic integration tests for the `/process` endpoint.

---

### License

Add your preferred license here (e.g., MIT, Apache‑2.0), and update this section accordingly.


