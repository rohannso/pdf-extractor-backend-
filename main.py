from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
import asyncio
import base64
import io as _io
import logging
import os
import tempfile
import time
import uuid

import fitz
import httpx
import pytesseract
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from langdetect import detect, LangDetectException
from PIL import Image
from pydantic import BaseModel
from sarvamai import SarvamAI


# ══════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("pdf_extractor")


# ══════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════

SARVAM_TRANSLATE_KEY = os.getenv("SARVAM_TRANSLATE_KEY", "sk_r0owzymh_rkpyE2i9tHTmHNMwGecU5paL")
SARVAM_TTS_KEY       = os.getenv("SARVAM_TTS_KEY", "sk_nya03pfa_ekUOnkiqKnUwQcliPfL5dEjh")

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

CHUNK_CHARS = 800


# ══════════════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════════════

class TranslationRequest(BaseModel):
    text: str
    source_language: str = "en-IN"
    target_language: str = "hi-IN"


TRANSLATION_LANGUAGES = {
    "hi-IN", "bn-IN", "ta-IN", "te-IN", "kn-IN",
    "ml-IN", "mr-IN", "gu-IN", "pa-IN", "od-IN", "en-IN",
}

TTS_LANGUAGES = {
    "hi-IN", "bn-IN", "ta-IN", "te-IN", "gu-IN",
    "kn-IN", "ml-IN", "mr-IN", "pa-IN", "od-IN", "en-IN",
}

TTS_VOICES = {
    # Male
    "shubh", "aditya", "rahul", "rohan", "amit", "dev", "ratan", "varun",
    "manan", "sumit", "kabir", "aayan", "ashutosh", "advait", "anand",
    "tarun", "sunny", "mani", "gokul", "vijay", "mohit", "rehan", "soham",
    # Female
    "ritu", "priya", "neha", "pooja", "simran", "kavya", "ishita", "shreya",
    "roopa", "amelia", "sophia", "tanya", "shruti", "suhani", "kavitha", "rupali",
}


class TTSRequest(BaseModel):
    text: str
    target_language: str = "hi-IN"
    speaker: str = "shubh"


# ══════════════════════════════════════════════════════════════════════
# GLOBAL CLIENTS
# ══════════════════════════════════════════════════════════════════════

http_client: httpx.AsyncClient | None = None
sarvam_translate_client: SarvamAI | None = None
sarvam_tts_client: SarvamAI | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and tear down global clients."""
    global http_client, sarvam_translate_client, sarvam_tts_client

    logger.info("Starting up — initializing clients...")

    http_client = httpx.AsyncClient(
        limits=httpx.Limits(
            max_keepalive_connections=20,
            max_connections=100,
            keepalive_expiry=30.0,
        ),
        timeout=httpx.Timeout(30.0),
    )
    sarvam_translate_client = SarvamAI(api_subscription_key=SARVAM_TRANSLATE_KEY)
    sarvam_tts_client       = SarvamAI(api_subscription_key=SARVAM_TTS_KEY)

    logger.info("✅ All clients initialized successfully")
    yield

    logger.info("Shutting down — closing clients...")
    if http_client:
        await http_client.aclose()
    logger.info("✅ Clients closed")


# ══════════════════════════════════════════════════════════════════════
# APP SETUP
# ══════════════════════════════════════════════════════════════════════

app = FastAPI(title="PDF Extractor - Optimized", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


# ── Request/response logging middleware ─────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    logger.info("→ %s %s", request.method, request.url.path)
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info("← %s %s | %d | %.1fms",
                request.method, request.url.path,
                response.status_code, elapsed)
    return response


# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════

def ocr_page(page: fitz.Page) -> str:
    """Render a PDF page to an image and run Tesseract OCR on it."""
    mat  = fitz.Matrix(2, 2)
    pix  = page.get_pixmap(matrix=mat)
    img  = Image.open(_io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img).strip()


def ocr_page_wrapper(page_data: tuple[int, bytes]) -> tuple[int, str]:
    """Open PDF from bytes, OCR one page by index. Thread-pool safe."""
    page_num, pdf_bytes = page_data
    doc  = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ocr_page(doc[page_num])
    doc.close()
    return page_num, text


def ocr_all_pages(page_data_list: list[tuple[int, bytes]]) -> list[tuple[int, str]]:
    """Process all pages sequentially inside a thread pool worker."""
    return [ocr_page_wrapper(pd) for pd in page_data_list]


def detect_language(text: str) -> str | None:
    """Return ISO 639-1 language code, or None if detection fails."""
    try:
        return detect(text)
    except LangDetectException:
        return None


def chunk_text(text: str, size: int = 850) -> list[str]:
    """Split text into chunks within Sarvam's 2000-char limit."""
    return [text[i : i + size] for i in range(0, len(text), size)]


# ══════════════════════════════════════════════════════════════════════
# API: /extract
# ══════════════════════════════════════════════════════════════════════

@app.post("/extract")
async def extract_pdf(
    file: UploadFile = File(...),
    target_language: str = Form("hi"),
):
    """Extract text from a PDF. Falls back to OCR if no selectable text found."""
    logger.info("extract | file=%s target_lang=%s", file.filename, target_language)

    if target_language not in INDIAN_LANGUAGES:
        logger.warning("extract | unsupported language: %s", target_language)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported language '{target_language}'. "
                f"Valid codes: {list(INDIAN_LANGUAGES.keys())}"
            ),
        )
    if not file.filename.lower().endswith(".pdf"):
        logger.warning("extract | non-PDF file uploaded: %s", file.filename)
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    logger.info("extract | file size: %.1f KB", len(contents) / 1024)

    try:
        doc = fitz.open(stream=contents, filetype="pdf")
    except Exception:
        logger.error("extract | failed to open PDF: %s", file.filename)
        raise HTTPException(status_code=422, detail="Could not open PDF file.")

    try:
        # Step 1: normal text extraction
        text_parts        = [p.get_text().strip() for p in doc]
        full_text         = "\n\n".join(t for t in text_parts if t)
        extraction_method = "text"

        # Step 2: fall back to OCR
        if not full_text.strip():
            logger.info("extract | no text layer found, falling back to OCR")
            extraction_method = "ocr"
            page_data_list    = [(i, contents) for i in range(len(doc))]
            loop              = asyncio.get_event_loop()

            with ThreadPoolExecutor(max_workers=4) as executor:
                ocr_results: list[tuple[int, str]] = await loop.run_in_executor(
                    executor, ocr_all_pages, page_data_list
                )

            ocr_results.sort(key=lambda x: x[0])
            full_text = "\n\n".join(text for _, text in ocr_results if text)

        if not full_text.strip():
            logger.error("extract | no text extracted even after OCR: %s", file.filename)
            raise HTTPException(status_code=422, detail="Could not extract text even with OCR.")

        detected_language = detect_language(full_text[:2000])
        logger.info("extract | done | pages=%d chars=%d method=%s detected_lang=%s",
                    len(doc), len(full_text), extraction_method, detected_language)

        return {
            "filename":               file.filename,
            "pages":                  len(doc),
            "characters":             len(full_text),
            "extraction_method":      extraction_method,
            "detected_language":      detected_language,
            "detected_language_name": (
                INDIAN_LANGUAGES.get(detected_language, {}).get("name")
                if detected_language else None
            ),
            "target_language":        target_language,
            "target_language_name":   INDIAN_LANGUAGES[target_language]["name"],
            "text":                   full_text,
        }

    finally:
        doc.close()


# ══════════════════════════════════════════════════════════════════════
# API: /translate
# ══════════════════════════════════════════════════════════════════════

@app.post("/translate")
async def translate_text(data: TranslationRequest):
    """Translate text to an Indian language using Sarvam AI."""
    logger.info("translate | src=%s tgt=%s chars=%d",
                data.source_language, data.target_language, len(data.text))

    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    if data.source_language not in TRANSLATION_LANGUAGES:
        logger.warning("translate | unsupported source lang: %s", data.source_language)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported source language '{data.source_language}'. Valid: {sorted(TRANSLATION_LANGUAGES)}",
        )
    if data.target_language not in TRANSLATION_LANGUAGES:
        logger.warning("translate | unsupported target lang: %s", data.target_language)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported target language '{data.target_language}'. Valid: {sorted(TRANSLATION_LANGUAGES)}",
        )
    if sarvam_translate_client is None:
        raise HTTPException(status_code=503, detail="Translation client not initialized.")

    chunks = chunk_text(data.text)
    logger.info("translate | split into %d chunk(s)", len(chunks))
    translated_chunks: list[str] = []

    for i, chunk in enumerate(chunks):
        try:
            response = sarvam_translate_client.text.translate(
                input=chunk,
                source_language_code=data.source_language,
                target_language_code=data.target_language,
                mode="formal",
                model="mayura:v1",
                numerals_format="native",
            )
            translated_chunks.append(response.translated_text)
            logger.info("translate | chunk %d/%d done", i + 1, len(chunks))
        except Exception as e:
            logger.error("translate | chunk %d failed: %s", i + 1, str(e))
            raise HTTPException(status_code=502, detail=f"Sarvam translation failed: {str(e)}")

    logger.info("translate | completed successfully")
    return {"translated_text": " ".join(translated_chunks)}


# ══════════════════════════════════════════════════════════════════════
# API: /tts
# ══════════════════════════════════════════════════════════════════════

@app.post("/tts")
def generate_audio(data: TTSRequest):
    """Convert text to speech and return an MP3 file."""
    logger.info("tts | lang=%s speaker=%s chars=%d",
                data.target_language, data.speaker, len(data.text))

    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    if data.target_language not in TTS_LANGUAGES:
        logger.warning("tts | unsupported language: %s", data.target_language)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported TTS language '{data.target_language}'. Valid: {sorted(TTS_LANGUAGES)}",
        )
    if data.speaker not in TTS_VOICES:
        logger.warning("tts | unknown speaker: %s", data.speaker)
        raise HTTPException(
            status_code=400,
            detail=f"Unknown speaker '{data.speaker}'. Valid: {sorted(TTS_VOICES)}",
        )
    if sarvam_tts_client is None:
        raise HTTPException(status_code=503, detail="TTS client not initialized.")

    filepath = os.path.join(tempfile.gettempdir(), f"audio_{uuid.uuid4().hex}.mp3")
    chunks   = chunk_text(data.text)
    logger.info("tts | split into %d chunk(s), output: %s", len(chunks), filepath)

    try:
        with open(filepath, "wb") as audio_file:
            for i, text_chunk in enumerate(chunks):
                try:
                    stream = sarvam_tts_client.text_to_speech.convert_stream(
                        text=text_chunk,
                        target_language_code=data.target_language,
                        speaker=data.speaker,
                        model="bulbul:v3",
                    )
                    for piece in stream:
                        audio_file.write(piece)
                    logger.info("tts | chunk %d/%d done", i + 1, len(chunks))
                except Exception as e:
                    logger.error("tts | chunk %d failed: %s", i + 1, str(e))
                    raise HTTPException(status_code=502, detail=f"Sarvam TTS failed: {str(e)}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error("tts | audio generation failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Audio generation failed: {str(e)}")

    logger.info("tts | completed successfully → %s", filepath)
    return FileResponse(
        path=filepath,
        media_type="audio/mpeg",
        filename="generated_audio.mp3",
    )