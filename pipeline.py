import re
from langdetect import detect
try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForTokenClassification, TokenClassificationPipeline
except Exception:
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None
    AutoModelForTokenClassification = None
    TokenClassificationPipeline = None

EMAIL_RE = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
PHONE_RE = re.compile(r'(\+?\d{1,3}[-.\s]?)?(\d{3,4}[-.\s]?\d{3,4}[-.\s]?\d{3,4})')
ONB_RE = re.compile(r'ONB[-_ ]?\d{3,6}|ONBOARD[-_ ]?ID[:\s]*\w+', re.I)
DATE_RE = re.compile(r'(\d{4}-\d{2}-\d{2})|(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})')

_translation = {}
_ner = None


def _guess_name(text: str):
    """
    Heuristic fallback for names when NER is unavailable.
    Looks at the first few non-empty lines for 1-4 word capitalized strings without digits/@.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines[:5]:
        if any(ch.isdigit() for ch in line) or '@' in line:
            continue
        words = line.split()
        if not (1 <= len(words) <= 4):
            continue
        if any(w.lower() in ('email', 'phone', 'onboarding', 'id', 'start', 'date', 'role') for w in words):
            continue
        if any(w[:1].isalpha() and w[:1].isupper() for w in words):
            return line
    return None

def load_translation_model():
    if _translation.get('model'):
        return
    try:
        model = "Helsinki-NLP/opus-mt-mul-en"
        tokenizer = AutoTokenizer.from_pretrained(model)
        m = AutoModelForSeq2SeqLM.from_pretrained(model)
        _translation['tokenizer'] = tokenizer
        _translation['model'] = m
    except Exception as e:
        print("Couldn't load translation model:", e)

def translate_text(text, src_lang=None):
    load_translation_model()
    if not _translation.get('model'):
        return text
    tok = _translation['tokenizer'](text, return_tensors='pt', truncation=True, max_length=512)
    out = _translation['model'].generate(**tok, max_length=512)
    return _translation['tokenizer'].decode(out[0], skip_special_tokens=True)

def load_ner():
    global _ner
    if _ner:
        return
    try:
        model = "dslim/bert-base-NER"
        _ner = TokenClassificationPipeline(model=AutoModelForTokenClassification.from_pretrained(model),
                                           tokenizer=AutoTokenizer.from_pretrained(model),
                                           aggregation_strategy='simple', framework='pt')
    except Exception as e:
        print("Couldn't load NER model:", e)
        _ner = None

def run_ner(text):
    load_ner()
    if not _ner:
        # fallback heuristics
        emails = EMAIL_RE.findall(text)
        phones = PHONE_RE.findall(text)
        phones = [''.join(p) for p in phones]
        entities = []
        guessed_name = _guess_name(text)
        if guessed_name:
            entities.append({'entity_group':'PER','word':guessed_name})
        for e in emails:
            entities.append({'entity_group':'EMAIL','word':e})
        for p in phones:
            entities.append({'entity_group':'PHONE','word':p})
        return entities
    return _ner(text)

def extract_fields(text, ner_entities):
    fields = {}
    # use entities
    for ent in ner_entities:
        label = ent.get('entity_group') or ent.get('entity') or ent.get('label')
        word = ent.get('word') or ent.get('text') or ent.get('entity')
        if not word: continue
        if label.upper() in ['PER','PERSON'] and 'name' not in fields:
            fields['name'] = {'value': word, 'confidence':0.9}
        if label.upper() == 'EMAIL' and 'email' not in fields:
            fields['email'] = {'value': word, 'confidence':0.99}
        if label.upper() in ['PHONE'] and 'phone' not in fields:
            fields['phone'] = {'value': word, 'confidence':0.95}
    # regex fallbacks
    if 'name' not in fields:
        guessed = _guess_name(text)
        if guessed:
            fields['name'] = {'value': guessed, 'confidence':0.6}
    m = EMAIL_RE.search(text)
    if m and 'email' not in fields:
        fields['email'] = {'value': m.group(0), 'confidence':0.99}
    m = PHONE_RE.search(text)
    if m and 'phone' not in fields:
        fields['phone'] = {'value': ''.join(m.groups()), 'confidence':0.95}
    m = ONB_RE.search(text)
    if m:
        fields['onboarding_id'] = {'value': m.group(0), 'confidence':0.98}
    m = DATE_RE.search(text)
    if m:
        fields['date'] = {'value': m.group(0), 'confidence':0.9}
    return fields

def process_raw_text(text, filename='doc'):
    try:
        lang = detect(text)
    except Exception:
        lang = 'unknown'
    translated = text
    if lang != 'en' and lang != 'unknown':
        try:
            translated = translate_text(text, src_lang=lang)
        except Exception:
            translated = text
    ner_entities = run_ner(translated)
    fields = extract_fields(translated, ner_entities)
    return {
        'document_id': filename,
        'language_detected': lang,
        'translated_to': 'en' if lang != 'en' and lang != 'unknown' else None,
        'translated_text': translated,
        'fields': fields,
        'ner_entities': ner_entities
    }
