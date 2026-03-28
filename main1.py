from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import fitz
import pytesseract
from PIL import Image
import io as _io
import httpx
import os
from langdetect import detect, LangDetectException
import requests
from fastapi.responses import StreamingResponse

app = FastAPI(title="PDF Extractor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ────────────────────────────────────────────────────────────
# All 22 scheduled Indian languages (+ English as base)
# Keys = your API's language codes, Values = NLLB FLORES-200 codes + display names
INDIAN_LANGUAGES: dict[str, dict] = {
    "en":  {"nllb": "eng_Latn", "name": "English"},
    "hi":  {"nllb": "hin_Deva", "name": "Hindi"},
    "bn":  {"nllb": "ben_Beng", "name": "Bengali"},
    "gu":  {"nllb": "guj_Gujr", "name": "Gujarati"},
    "kn":  {"nllb": "kan_Knda", "name": "Kannada"},
    "ml":  {"nllb": "mal_Mlym", "name": "Malayalam"},
    "mr":  {"nllb": "mar_Deva", "name": "Marathi"},
    "or":  {"nllb": "ory_Orya", "name": "Odia"},
    "pa":  {"nllb": "pan_Guru", "name": "Punjabi"},
    "ta":  {"nllb": "tam_Taml", "name": "Tamil"},
    "te":  {"nllb": "tel_Telu", "name": "Telugu"},
    "as":  {"nllb": "asm_Beng", "name": "Assamese"},
    "mai": {"nllb": "mai_Deva", "name": "Maithili"},
    "sa":  {"nllb": "san_Deva", "name": "Sanskrit"},
    "ur":  {"nllb": "urd_Arab", "name": "Urdu"},
    "ne":  {"nllb": "npi_Deva", "name": "Nepali"},
    "sd":  {"nllb": "snd_Arab", "name": "Sindhi"},
    "kok": {"nllb": "kok_Deva", "name": "Konkani"},
    "doi": {"nllb": "dgo_Deva", "name": "Dogri"},
    "mni": {"nllb": "mni_Mtei", "name": "Manipuri"},
    "sat": {"nllb": "sat_Olck", "name": "Santali"},
    "ks":  {"nllb": "kas_Arab", "name": "Kashmiri"},
    "bo":  {"nllb": "bod_Tibt", "name": "Bodo"},
}

CHUNK_CHARS = 800  # NLLB safe input limit


# ── Exception handler ─────────────────────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


# ── Helpers ───────────────────────────────────────────────────────────

def ocr_page(page) -> str:
    mat = fitz.Matrix(2, 2)
    pix = page.get_pixmap(matrix=mat)
    img = Image.open(_io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img).strip()


def split_chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    chunks, text = [], text.strip()
    while len(text) > size:
        cut = text.rfind("\n", 0, size)
        if cut == -1:
            cut = text.rfind(". ", 0, size)
        if cut == -1:
            cut = size
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return chunks


def detect_language(text: str) -> str | None:
    """
    Returns your API's language code (e.g. 'hi', 'ta') or None.
    Only returns codes that exist in INDIAN_LANGUAGES.
    """
    try:
        iso = detect(text[:500])
        return iso if iso in INDIAN_LANGUAGES else None
    except LangDetectException:
        return None

@app.post("/extract")
async def extract_pdf(file: UploadFile = File(...),target_language: str = Form("hi"),):
    # Validate
    if target_language not in INDIAN_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{target_language}'. "
                   f"Valid codes: {list(INDIAN_LANGUAGES.keys())}",
        )
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    try:
        doc = fitz.open(stream=contents, filetype="pdf")
    except Exception:
        raise HTTPException(status_code=422, detail="Could not open PDF file.")

    # ── Step 1: Extract text ─────────────────────────────────────────
    text_parts = []
    extraction_method = "text"

    for page in doc:
        t = page.get_text().strip()
        if t:
            text_parts.append(t)

    full_text = "\n\n".join(text_parts)

    if not full_text.strip():
        extraction_method = "ocr"
        text_parts = []
        for page in doc:
            t = ocr_page(page)
            if t:
                text_parts.append(t)
        full_text = "\n\n".join(text_parts)

    if not full_text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text even with OCR.")

    # ── Step 2: Detect language ──────────────────────────────────────
    detected_language = detect_language(full_text)  # e.g. "en", "hi", or None
    translated = False
    final_text = full_text


    return {
        "filename": file.filename,
        "pages": len(doc),
        "characters": len(final_text),
        "extraction_method": extraction_method,
        "detected_language": detected_language,
        "detected_language_name": INDIAN_LANGUAGES.get(detected_language, {}).get("name") if detected_language else None,
        "target_language": target_language,
        "target_language_name": INDIAN_LANGUAGES[target_language]["name"],
        "text": final_text,
    }


@app.get("/health")
def health():
    return {"status": "ok"}

from fastapi import FastAPI
from pydantic import BaseModel
from sarvamai import SarvamAI

# Sarvam client
client = SarvamAI(
    api_subscription_key="sk_r0owzymh_rkpyE2i9tHTmHNMwGecU5paL"
)

# request model
class TranslationRequest(BaseModel):
    text: str
    source_language: str = "en-IN"
    target_language: str = "hi-IN"

def chunk_text(text, size=850):
    """Split text into chunks under Sarvam's 2000 char limit""" 
    return [text[i:i + size] for i in range(0, len(text), size)]

@app.post("/translate") 
async def translate_text(data: TranslationRequest): 
    chunks = chunk_text(data.text) 
    translated_chunks = [] 
    for chunk in chunks: 
        response = client.text.translate( 
            input=chunk, 
            source_language_code=data.source_language, 
            target_language_code=data.target_language,  
            mode="formal", 
            model="mayura:v1", 
            numerals_format="native" ) 
        translated_chunks.append(response.translated_text) 
    final_translation = " ".join(translated_chunks) 
    return { "translated_text": final_translation }

import requests
from fastapi.responses import FileResponse

API_KEY = "sk_nya03pfa_ekUOnkiqKnUwQcliPfL5dEjh"
API_URL = "https://api.sarvam.ai/text-to-speech/stream"



class TTSRequest(BaseModel):
    text: str


def split_text(text, chunk_size=800):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]


@app.post("/generate-audio")
def generate_audio(data: TTSRequest):

    headers = {
        "api-subscription-key": API_KEY,
        "Content-Type": "application/json"
    }

    chunks = split_text(data.text)

    with open("output.mp3", "wb") as final_audio:

        for chunk_text in chunks:

            payload = {
                "text": chunk_text,
                "target_language_code": "hi-IN",
                "speaker": "shubh",
                "model": "bulbul:v3",
                "pace": 1.1,
                "speech_sample_rate": 22050,
                "output_audio_codec": "mp3",
                "enable_preprocessing": True
            }

            with requests.post(API_URL, headers=headers, json=payload, stream=True) as response:
                response.raise_for_status()

                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        final_audio.write(chunk)

    return FileResponse("output.mp3", media_type="audio/mpeg", filename="output.mp3")

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import FileResponse
from sarvamai import SarvamAI
import uuid
client = SarvamAI(
    api_subscription_key="sk_nya03pfa_ekUOnkiqKnUwQcliPfL5dEjh"
)


def split_text(text, limit=3000):
    chunks = []
    for i in range(0, len(text), limit):
        chunks.append(text[i:i+limit])
    return chunks


@app.post("/tts")
def generate_audio(data: TTSRequest):

    filename = f"audio_{uuid.uuid4().hex}.mp3"
    text_chunks = split_text(data.text)

    with open(filename, "wb") as final_audio:

        for chunk_text in text_chunks:

            stream = client.text_to_speech.convert_stream(
                text=chunk_text,
                target_language_code="hi-IN",
                speaker="shubh",
                model="bulbul:v3"
            )

            for chunk in stream:
                final_audio.write(chunk)

    return FileResponse(
        filename,
        media_type="audio/mpeg",
        filename="generated_audio.mp3"
    )