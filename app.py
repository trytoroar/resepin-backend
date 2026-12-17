"""
Resepin Recipe Extractor Service
================================
Pipeline:
  1. yt-dlp + FFmpeg  -> unduh audio + caption/metadata dari link video publik
  2. faster-whisper   -> transkripsi audio (ID/EN, tahan noise & musik)
  3. LLM (opsional)   -> gabungkan transkrip + caption -> title/ingredients/
                         instructions/cookware yang rapi
                         (tanpa OPENAI_API_KEY -> pakai normalizer heuristik)

Endpoint:
  GET  /health   -> status service
  POST /extract  -> {"url": "https://www.tiktok.com/@user/video/123"} ->
                    {"title","cookware","ingredients","instructions",...}

Jalankan:
  backend/.venv/Scripts/python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # python-dotenv opsional
    pass

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Endpoint LLM. Bisa diganti ke provider lain yang OpenAI-compatible:
#   Groq      : https://api.groq.com/openai/v1
#   Gemini    : https://generativelanguage.googleapis.com/v1beta/openai
#   OpenRouter: https://openrouter.ai/api/v1
#   Ollama    : http://127.0.0.1:11434/v1  (lokal, tanpa key)
OPENAI_BASE_URL = os.getenv(
    "OPENAI_BASE_URL", "https://api.openai.com/v1"
).rstrip("/")
MAX_AUDIO_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", "300"))

app = FastAPI(title="Resepin Recipe Extractor", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_whisper = None
_openai_whisper = None


def get_whisper():
    """Lazy-load model Whisper sekali saja (download otomatis run pertama)."""
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel

        _whisper = WhisperModel(
            WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=8
        )
    return _whisper


def _faster_whisper_cached() -> bool:
    """True kalau model CTranslate2 faster-whisper sudah ada di cache lokal."""
    import glob

    pat = os.path.expanduser(
        f"~/.cache/huggingface/hub/models--Systran--faster-whisper-"
        f"{WHISPER_MODEL}/snapshots/*/model.bin"
    )
    return bool(glob.glob(pat))


_openai_whisper_models: dict[str, Any] = {}


def _load_openai_whisper(name: str | None = None):
    """Fallback: openai-whisper (torch). Model .pt diunduh dari CDN OpenAI.

    Model disimpan per nama, supaya video panjang bisa memakai model
    lebih kecil (lebih cepat) tanpa membuang model utama.
    """
    global _openai_whisper
    name = name or WHISPER_MODEL
    if name not in _openai_whisper_models:
        import whisper as openai_whisper_lib

        _openai_whisper_models[name] = openai_whisper_lib.load_model(name)
    _openai_whisper = _openai_whisper_models[name]
    return _openai_whisper


class ExtractRequest(BaseModel):
    url: str
    # debug/uji cepat: lewati transkripsi (hanya caption)
    transcribe: bool = True
    # OCR frame video (teks yang menempel di video)
    ocr: bool = True

    @field_validator("url")
    @classmethod
    def must_be_url(cls, v: str) -> str:
        v = v.strip()
        if not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("url harus diawali http:// atau https://")
        return v


# ---------------------------------------------------------------- 1. INGESTION
def download_audio_and_caption(url: str, workdir: str) -> dict[str, Any]:
    """Unduh VIDEO (untuk OCR frame) + ekstrak AUDIO (untuk Whisper)
    + ambil caption/metadata via yt-dlp."""
    import yt_dlp

    outtmpl = os.path.join(workdir, "%(id)s.%(ext)s")

    class _QuietLogger:
        def debug(self, msg):
            pass

        def info(self, msg):
            pass

        def warning(self, msg):
            pass

        def error(self, msg):
            pass

    opts: dict[str, Any] = {
        "outtmpl": outtmpl,
        # video <=480p (untuk OCR teks di layar) + audio terbaik
        "format": "bv*[height<=480]+ba/b[height<=480]/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        # penting: jangan menulis progress ke stdout (proses server bisa
        # gagal dengan OSError [Errno 22] bila pipe-nya tertutup)
        "noprogress": True,
        "logger": _QuietLogger(),
        "writesubtitles": False,
        "socket_timeout": 30,
        "retries": 3,
        # YouTube butuh JS runtime untuk beberapa format -> pakai node bila ada
        "js_runtimes": {"node": {}},
        # Client alternatif supaya tidak kena SABR-only streaming
        "extractor_args": {
            "youtube": {"player_client": ["android", "ios", "tv"]}
        },
        "postprocessors": [],
    }
    # TikTok sering butuh impersonasi TLS browser -> pakai curl_cffi bila ada
    try:
        import curl_cffi  # noqa: F401
        from yt_dlp.networking.impersonate import ImpersonateTarget

        opts["impersonate"] = ImpersonateTarget("chrome")
    except Exception:
        pass

    # Retry: YouTube kadang menolak ("page needs to be reloaded"),
    # TikTok kadang reset koneksi -> coba ulang dengan client lain.
    last_err: Exception | None = None
    info: dict[str, Any] | None = None
    for attempt in range(3):
        try:
            if attempt == 1:
                opts["extractor_args"] = {
                    "youtube": {
                        "player_client": ["web_safari", "tv_embedded", "mweb"]
                    }
                }
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            break
        except Exception as e:
            last_err = e
            time.sleep(2)
    if info is None:
        raise last_err if last_err else RuntimeError("download gagal")

    if info.get("_type") == "playlist" and info.get("entries"):
        info = info["entries"][0]

    video_id = info.get("id") or uuid.uuid4().hex[:8]
    media_path = None
    for name in os.listdir(workdir):
        if name.startswith(str(video_id)) and name.lower().endswith(
            (".mp4", ".mkv", ".webm", ".mov")
        ):
            media_path = os.path.join(workdir, name)
            break
    if media_path is None:  # fallback: file video apa pun di workdir
        for name in os.listdir(workdir):
            if name.lower().endswith((".mp4", ".mkv", ".webm", ".mov")):
                media_path = os.path.join(workdir, name)
                break
    if media_path is None:  # fallback terakhir: audio saja
        for name in os.listdir(workdir):
            if name.lower().endswith((".mp3", ".m4a", ".opus", ".wav")):
                media_path = os.path.join(workdir, name)
                break
    if media_path is None:
        raise RuntimeError("Gagal mengunduh video dari link tersebut")

    # audio mono 16k untuk Whisper
    audio_path = os.path.join(workdir, "audio.wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", media_path,
             "-ac", "1", "-ar", "16000", audio_path],
            check=True, capture_output=True,
        )
    except Exception:
        audio_path = media_path  # biar Whisper pakai file aslinya

    caption = " ".join(
        x for x in [info.get("title") or "", info.get("description") or ""] if x
    ).strip()

    return {
        "id": str(video_id),
        "title": (info.get("title") or "").strip(),
        "caption": caption,
        "uploader": info.get("uploader") or info.get("channel") or "",
        "duration": info.get("duration") or 0,
        "webpage_url": info.get("webpage_url") or url,
        "audio_path": audio_path,
        "media_path": media_path,
    }


# -------------------------------------------------------------- 2. TRANSCRIBE
def transcribe_api(audio_path: str) -> dict[str, Any] | None:
    """Transkripsi lewat API OpenAI-compatible (mis. Groq Whisper).

    Dipakai di hosting kecil (CPU lemah) supaya tidak perlu menjalankan
    Whisper lokal. Aktif bila TRANSCRIBE_API_URL & TRANSCRIBE_API_KEY diisi.
    """
    base = os.getenv("TRANSCRIBE_API_URL", "").strip()
    key = os.getenv("TRANSCRIBE_API_KEY", "").strip()
    model = os.getenv("TRANSCRIBE_API_MODEL", "whisper-large-v3-turbo")
    if not base or not key:
        return None
    try:
        ext = os.path.splitext(audio_path)[1].lower().lstrip(".")
        mime = {
            "mp4": "video/mp4", "m4a": "audio/mp4", "webm": "video/webm",
            "mp3": "audio/mpeg", "wav": "audio/wav", "ogg": "audio/ogg",
        }.get(ext, "audio/mpeg")
        with open(audio_path, "rb") as f:
            files = {"file": (os.path.basename(audio_path), f, mime)}
            data = {"model": model, "language": "id", "response_format": "json"}
            with httpx.Client(timeout=120) as client:
                r = client.post(
                    f"{base.rstrip('/')}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {key}"},
                    files=files,
                    data=data,
                )
        if r.status_code >= 400:
            print(f"[transcribe_api] HTTP {r.status_code}: {r.text[:200]}")
            return None
        return {
            "text": (r.json().get("text") or "").strip(),
            "language": "id",
            "engine": f"api-{model}",
        }
    except Exception as e:  # noqa: BLE001
        print(f"[transcribe_api] gagal: {type(e).__name__}: {e}")
        return None


def transcribe_audio(audio_path: str, model_name: str | None = None) -> dict[str, Any]:
    engine = os.getenv("TRANSCRIBE_ENGINE", "auto")
    use_faster = engine == "faster" or (
        engine == "auto" and _faster_whisper_cached()
    )
    if use_faster:
        model = get_whisper()
        segments, info = model.transcribe(
            audio_path,
            beam_size=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            condition_on_previous_text=False,
        )
        parts = [
            seg.text.strip() for seg in segments
            if seg.text and seg.text.strip()
        ]
        return {
            "text": " ".join(parts).strip(),
            "language": getattr(info, "language", "") or "",
            "engine": f"faster-whisper-{WHISPER_MODEL}",
        }

    # Fallback: openai-whisper (torch CPU)
    model = _load_openai_whisper(model_name)
    result = model.transcribe(
        audio_path,
        fp16=False,
        verbose=False,
        beam_size=1,                 # greedy -> ~30-40% lebih cepat
        best_of=1,
        condition_on_previous_text=False,
        temperature=0.0,
    )
    return {
        "text": (result.get("text") or "").strip(),
        "language": result.get("language") or "",
        "engine": f"openai-whisper-{model_name or WHISPER_MODEL}",
    }


# ------------------------------------------------------------------ 2b. OCR
_ocr_engine = None


def get_ocr():
    """Lazy-load RapidOCR (deteksi teks di frame video)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR(det_limit_side_len=400)
    return _ocr_engine


def ocr_video(video_path: str, workdir: str, max_frames: int = 60) -> dict[str, Any]:
    """Ambil teks yang MENEMPEL di video (overlay / caption in-frame).

    Frame tiap 2 detik, buang frame duplikat (mpdecimate), skala 480px,
    OCR paralel 4 thread. Teks digabung, duplikat dibuang, urutan dijaga.
    """
    frames_dir = os.path.join(workdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    pattern = os.path.join(frames_dir, "f_%04d.png")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
             "-vf", "mpdecimate,fps=1/2,scale=400:-2",
             "-frames:v", str(max_frames), "-pix_fmt", "rgb24", pattern],
            check=True, capture_output=True, timeout=240,
        )
    except Exception as e:
        return {"text": "", "frames": 0, "error": f"{type(e).__name__}: {e}"}

    files = sorted(glob.glob(os.path.join(frames_dir, "f_*.png")))
    if not files:
        return {"text": "", "frames": 0}

    ocr = get_ocr()

    def run(path: str) -> list[str]:
        try:
            res, _ = ocr(path)
            return [str(r[1]) for r in (res or [])]
        except Exception:
            return []

    lines: list[str] = []
    seen: set[str] = set()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for frame_lines in ex.map(run, files):
            for raw in frame_lines:
                t = re.sub(r"\s+", " ", raw).strip(" .,-|:")
                if len(t) < 2:
                    continue
                key = t.lower()
                if key in seen:
                    continue
                seen.add(key)
                lines.append(t)

    return {"text": "\n".join(lines), "frames": len(files)}


# --------------------------------------------------------------- 3. NORMALIZE
COOKWARE_WORDS = [
    "wajan", "teflon", "panci", "kuali", "pisau", "talenan", "sutil", "spatula",
    "kompor", "kukusan", "dandang", "blender", "chopper", "oven", "air fryer",
    "rice cooker", "mangkok", "baskom", "saringan", "parutan", "sendok",
    "garpu", "tusuk sate", "grill", "panggangan", "mixer", "loyang",
]

ING_STOP_WORDS = ("cara", "langkah", "instruction", "tutorial", "follow", "like")


def _clean_line(s: str) -> str:
    s = re.sub(r"^[\-\*\u2022•\d\.\)\s]+", "", s)
    s = re.sub(r"#\S+", "", s)
    s = re.sub(r"[^\w\s\-\.,:/%()&+]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


UNITS = (
    "gram", "gr", "kg", "ml", "liter", "sdm", "sdt", "siung", "buah", "butir",
    "batang", "lembar", "ruas", "bungkus", "sachet", "piring", "mangkok",
    "ons", "cm", "potong", "ekor", "ikat", "bonggol", "slice", "pack",
    "sejumput", "seikat", "segelas", "secukupnya",
)


def _split_measure(text: str) -> dict[str, str]:
    """'tahu 4 buah' / 'tahu: 4 buah' / '500ml air' / '1sdm tepung' -> name + measure."""
    t = text.strip()
    m = re.match(r"^(.*?)\s*[:\-]\s*(.+)$", t)
    if m:
        return {"name": m.group(1).strip(), "measure": m.group(2).strip()}
    # takaran di DEPAN tanpa spasi: "500mlair", "1sdm tepungmaizena", "2 bonggol jagung"
    m = re.match(
        r"^(\d+(?:[.,]\d+)?)\s*(" + "|".join(UNITS) + r")\s*(.+)$",
        t, flags=re.IGNORECASE,
    )
    if m and m.group(3).strip():
        return {
            "name": _strip_container(m.group(3)),
            "measure": f"{m.group(1)} {m.group(2)}".strip(),
        }
    # takaran di BELAKANG: "tahu 4 buah"
    m = re.match(
        r"^(.*?)\s+(\d[\d\s/.,]*\s*(?:" + "|".join(UNITS) + r").*)$",
        t, flags=re.IGNORECASE,
    )
    if m:
        return {"name": _strip_container(m.group(1)), "measure": m.group(2).strip()}
    return {"name": _strip_container(t), "measure": ""}


CONTAINER_WORDS = ("bungkus", "pack", "sachet", "pcs", "buah", "butir", "lembar",
                   "batang", "siung", "slice", "potong", "ekor", "ikat", "dari")


def _strip_container(name: str) -> str:
    """'bungkus susu Full Cream' -> 'susu Full Cream'."""
    n = name.strip()
    for _ in range(2):
        parts = n.split(None, 1)
        if len(parts) == 2 and parts[0].lower() in CONTAINER_WORDS:
            n = parts[1].strip()
        else:
            break
    return n


def _clean_title(raw: str, fallback: str) -> str:
    """Judul video biasanya panjang: 'NASI GORENG - ... #SHORTS deskripsi'.
    Ambil bagian depan saja, buang hashtag/emoji/deskripsi promosi."""
    t = re.sub(r"#\S+", " ", raw or "")
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[^\w\s\-\.,&'()/+]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    # potong di pemisah umum judul video
    for sep in [" | ", " - ", " – ", " — "]:
        if sep in t:
            t = t.split(sep)[0].strip()
    # potong frasa promosi yang umum
    low = t.lower()
    for marker in ["easiest", "resep mudah", "tutorial", "full recipe",
                   "find all my recipes", "follow", "subscribe"]:
        idx = low.find(marker)
        if idx > 8:
            t = t[:idx].strip()
            low = t.lower()
    t = t.strip(" .,-|:")
    return (t[:60] if t else fallback).strip()


UNIT = (
    r"(kilo|kilogram|kg|gram|gr|ons|siung|biji|bks|bungkus|batang|ruas|"
    r"sdt|sdm|buah|butir|lembar|ml|liter|piring|mangkok|ekor|ikat|"
    r"potong|sachet|pak|cup|gelas)"
)


def _inline_ingredients(text: str) -> list[dict[str, str]]:
    """Caption TikTok biasanya satu paragraf: 'Ikan gembung 1 kilo Bawang
    putih 5 siung Cabe kecil 20 biji ...'. Deteksi pola '<nama> <angka> <satuan>'."""
    out: list[dict[str, str]] = []
    matches = list(
        re.finditer(r"(\d+(?:[.,]\d+)?|\d+/\d+)\s*" + UNIT + r"\b", text, re.I)
    )
    prev = 0
    for m in matches:
        raw = text[prev:m.start()]
        name = re.sub(
            r"^(resep(\s+nya)?|bahan|bumbu|dan|untuk(\s+toping|\s+topping)?|"
            r"toping|topping|iris|,|\s)+",
            "", raw.strip(), flags=re.I,
        )
        words = name.split()
        if len(words) > 4:          # nama bahan biasanya di belakang
            name = " ".join(words[-4:])
        name = re.sub(
            r"^(resep(\s+nya)?|bahan|bumbu|dan|untuk(\s+toping|\s+topping)?|"
            r"toping|topping|iris|,|\s)+",
            "", name, flags=re.I,
        ).strip(" ,.-:")
        if len(name) >= 3:
            key = name.lower()
            if key not in {i["name"].lower() for i in out}:
                out.append({
                    "name": name,
                    "measure": (m.group(1) + " " + m.group(2)).strip(),
                })
        prev = m.end()
    return out


STEP_MARKERS = (
    "cara membuat", "cara masak", "cara memasak", "langkah", "semua bahan",
    "kemudian tumis", "cara bikin",
)


def _inline_steps(text: str) -> list[dict[str, Any]]:
    """Ambil bagian 'cara membuat' dari paragraf lalu pecah per langkah."""
    low = text.lower()
    start = -1
    for m in STEP_MARKERS:
        i = low.find(m)
        if i != -1 and (start == -1 or i < start):
            start = i
    body = text[start:] if start != -1 else text
    parts = re.split(
        r"(?<=[\.\!\?])\s+|\bkemudian\b|\bsetelah itu\b|\blalu\b|\bselanjutnya\b",
        body, flags=re.I,
    )
    steps: list[dict[str, Any]] = []
    for p in parts:
        c = _clean_line(p)
        if len(c) > 12 and not c.lower().startswith(("resep", "bahan", "bumbu")):
            steps.append({"text": c, "sub": [], "timers": []})
    return steps[:20]


def _short_title(caption: str, fallback: str) -> str:
    """Judul = kalimat pertama caption (sebelum titik), maks 6 kata."""
    first = (caption or "").strip().split("\n")[0]
    cand = re.split(r"\bresep\b", first, flags=re.I)[0].strip()
    if not cand:
        cand = first
    # potong di akhir kalimat pertama: "Creamy Jasuke. Manis, gurih..." -> "Creamy Jasuke"
    m = re.match(r"^(.{3,60}?)[\.\!\?]\s", cand + " ")
    if m:
        cand = m.group(1)
    words = cand.split()[:6]
    cand = " ".join(words).strip(" ,.-:|")
    return _clean_title(cand, fallback)


COOK_VERBS = (
    "rebus", "tumis", "goreng", "kukus", "aduk", "masukkan", "haluskan",
    "campur", "tuang", "sajikan", "panaskan", "siapkan", "potong", "iris",
    "blender", "bakar", "didihkan", "angkat", "tiriskan", "koreksi",
    "matikan", "sisihkan", "rendam", "kupas", "cincang", "geprek", "ulek",
    "giling", "bentuk", "oles", "taburi", "siram", "masak", "tambahkan",
    "beri", "saring", "pipil", "parut", "belah", "balur", "lumuri", "tiris",
)

FOOD_WORDS = (
    "bawang", "cabe", "cabai", "garam", "gula", "telur", "tepung", "susu",
    "jagung", "keju", "mentega", "minyak", "air", "nasi", "mie", "ayam",
    "ikan", "tempe", "tahu", "santan", "daun", "jahe", "kunyit", "kemiri",
    "merica", "kecap", "saus", "terasi", "es", "bubuk", "daging", "udang",
    "sayur", "tomat", "kentang", "wortel", "ketan", "kelapa", "pisang",
    "coklat", "kental", "manis", "asin", "kaldu", "penyedap", "seledri",
    "bombay", "sereh", "lengkuas", "ketumbar", "pala", "kayu", "vanili",
    "baking", "ragi", "soda", "maizena", "tapioka", "bihun", "kwetiau",
)


def _ocr_merge_lines(lines: list[str]) -> list[str]:
    """OCR memecah satu kalimat jadi beberapa kotak teks.

    - baris yang isinya HANYA takaran ("250ml") digabung ke baris berikutnya
    - baris lanjutan ("yang telah dipipil", "dan ...") digabung ke baris sebelumnya
    """
    units = "|".join(UNITS)
    out: list[str] = []
    pending = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:" + units + r")?", line, flags=re.I):
            pending = (pending + " " + line).strip()
            continue
        if out and re.match(r"^(yang|yg|dan|atau|serta|dengan)\b", line, flags=re.I):
            out[-1] = (out[-1] + " " + line).strip()
            continue
        out.append((pending + " " + line).strip())
        pending = ""
    if pending:
        out.append(pending)
    return out


def _ocr_split(ocr_text: str, title: str = "") -> tuple[list[dict], list[dict]]:
    """Pisahkan teks OCR menjadi bahan & langkah.

    Teks overlay di video biasanya berupa baris pendek: nama bahan,
    takaran, atau instruksi singkat ('Rebus 5 menit', 'Aduk rata').
    """
    ings: list[dict] = []
    steps: list[dict] = []
    title_key = (title or "").strip().lower()
    for line in _ocr_merge_lines((ocr_text or "").splitlines()):
        line = line.strip(" .,-|:")
        if len(line) < 2:
            continue
        low = line.lower()
        if title_key and low == title_key:
            continue
        numbered = re.match(r"^\d+[\.\)]\s*(.+)$", line)
        if numbered:
            steps.append({"text": numbered.group(1).strip(), "sub": [], "timers": []})
            continue
        if any(low.startswith(v) for v in COOK_VERBS):
            steps.append({"text": line, "sub": [], "timers": []})
            continue
        has_unit = re.search(
            r"(\d|secukupnya|sesuai selera|sejumput|seikat|segelas|"
            r"sdm|sdt|siung|buah|butir|lembar|batang|ruas|gram|gr|kg|ml|"
            r"liter|ons|bks|bungkus|sachet|piring|mangkok|potong|ekor|ikat)",
            low,
        )
        has_food = any(w in low for w in FOOD_WORDS)
        if len(line) <= 70 and (has_unit or has_food):
            ings.append(_split_measure(line))
    return ings, steps


def heuristic_normalize(caption: str, transcript: str, fallback_title: str,
                        ocr_text: str = "") -> dict:
    text = (caption + "\n" + ocr_text + "\n" + transcript).strip()
    low = text.lower()

    # ---- title
    title = ""
    for line in caption.splitlines():
        cand = _clean_line(line)
        if len(cand) >= 4 and not cand.lower().startswith(ING_STOP_WORDS):
            title = cand
            break
    if not title:
        for line in transcript.split("."):
            cand = _clean_line(line)
            if len(cand) >= 8:
                title = cand
                break
    if not title:
        title = fallback_title
    # caption kosong -> judul biasanya baris pertama teks overlay video
    if not caption.strip() and ocr_text.strip():
        first_ocr = ocr_text.strip().splitlines()[0].strip()
        if len(first_ocr) >= 4:
            title = _clean_title(first_ocr, fallback_title)
    title = _short_title(caption, fallback_title) if caption.strip() else _clean_title(title, fallback_title)

    # ---- ingredients (baris setelah kata "bahan"/"bumbu")
    ingredients: list[dict[str, str]] = []
    lines = [ln for ln in re.split(r"[\n\r]+", text) if ln.strip()]
    in_ing = False
    for ln in lines:
        c = _clean_line(ln)
        cl = c.lower()
        if re.match(r"^(bahan|bumbu|ingredients?)\b", cl):
            in_ing = True
            tail = re.sub(r"^(bahan|bumbu|ingredients?)[\s\-:]*", "", cl)
            if tail:
                ingredients.append(_split_measure(tail))
            continue
        if re.match(r"^(cara|langkah|instruction|tutorial|step)\b", cl):
            in_ing = False
        if in_ing and c and len(c) <= 80:
            ingredients.append(_split_measure(c))
    if not ingredients:  # fallback: ambil baris yang mengandung angka+satuan
        for ln in lines:
            c = _clean_line(ln)
            if re.search(
                r"\d+\s*(gram|gr|g|ml|sdm|sdt|siung|buah|butir|batang|lembar|"
                r"ruas|piring|ons|kg|liter)",
                c,
                flags=re.IGNORECASE,
            ) and len(c) <= 80:
                ingredients.append(_split_measure(c))
    # dedupe + batas 25
    seen, uniq = set(), []
    for ing in ingredients:
        key = ing["name"].lower()
        if key and key not in seen:
            seen.add(key)
            uniq.append(ing)
    ingredients = uniq[:25]
    if not ingredients:            # caption satu paragraf tanpa header
        ingredients = _inline_ingredients(text)[:25]

    # ---- instructions
    steps: list[dict[str, Any]] = []
    in_steps = False
    for ln in lines:
        c = _clean_line(ln)
        cl = c.lower()
        if re.match(r"^(cara|langkah|instruction|tutorial|step)\b", cl):
            in_steps = True
            tail = re.sub(
                r"^(cara(\s+(membuat|masak|memasak))?|langkah(\s+\w+)?|"
                r"instruction|tutorial|step)[\s\-:\d]*",
                "",
                cl,
            )
            if len(tail) > 8:
                steps.append({"text": tail, "sub": [], "timers": []})
            continue
        if in_steps and c and len(c) > 8:
            steps.append({"text": c, "sub": [], "timers": []})
    if not steps and transcript.strip():   # narasi audio -> pecah per langkah
        steps = _inline_steps(transcript)
    ocr_ings, ocr_steps = _ocr_split(ocr_text, title)
    # daftar bahan dari overlay video biasanya paling akurat -> utamakan
    if len(ocr_ings) >= 2 and len(ocr_ings) >= len(ingredients):
        ingredients = ocr_ings[:25]
    elif not ingredients:
        ingredients = ocr_ings[:25]
    if not steps:
        steps = ocr_steps[:20]
    if not steps:
        for s in re.split(r"(?<=[\.\!\?])\s+", transcript):
            c = _clean_line(s)
            if len(c) > 15:
                steps.append({"text": c, "sub": [], "timers": []})
    steps = steps[:20]

    # ---- cookware (kata kunci alat masak)
    cookware: list[str] = []
    for w in COOKWARE_WORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", low) and w not in cookware:
            cookware.append(w)

    return {
        "title": title or fallback_title,
        "cookware": cookware[:10],
        "ingredients": ingredients,
        "instructions": steps,
        "engine": "heuristic",
    }


# ============================================================
# LIGHT MODE — tanpa Whisper/OCR (untuk hosting gratis 512 MB)
# Audio dikirim langsung ke LLM (Gemini mendukung input audio),
# sehingga transkripsi + penyusunan resep dilakukan dalam 1 panggilan.
# Aktifkan dengan environment: LIGHT_MODE=1
# ============================================================
LIGHT_MODE = os.getenv("LIGHT_MODE", "0").strip() in ("1", "true", "yes")

AUDIO_PROMPT = """Kamu adalah asisten resep. Dengarkan AUDIO dan baca CAPTION video memasak berikut.

Balas HANYA dengan JSON valid (tanpa markdown) dengan skema:
{
  "transcript": "transkripsi narasi audio apa adanya (bahasa aslinya)",
  "title": "judul resep singkat, maksimal 60 karakter",
  "cookware": ["alat masak yang benar-benar disebut"],
  "ingredients": [{"name": "nama bahan", "measure": "takaran"}],
  "instructions": [{"text": "satu langkah memasak"}]
}

Aturan:
- Gunakan isi audio sebagai sumber utama; caption hanya pelengkap.
- Jangan mengarang bahan atau langkah yang tidak disebut.
- Jika takaran tidak disebut, kosongkan "measure".
- Langkah harus urut dan berupa kalimat perintah singkat.
- Nama bahan dalam bahasa Indonesia.

CAPTION:
{caption}
"""


def _download_audio_only(url: str, workdir: str) -> dict[str, Any]:
    """Unduh AUDIO saja (lebih cepat & ringan daripada video)."""
    import yt_dlp

    class _Q:
        def debug(self, msg): pass
        def info(self, msg): pass
        def warning(self, msg): pass
        def error(self, msg): pass

    opts: dict[str, Any] = {
        "outtmpl": os.path.join(workdir, "%(id)s.%(ext)s"),
        "format": "ba/b",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": _Q(),
        "socket_timeout": 30,
        "retries": 3,
    }
    try:
        from yt_dlp.networking.impersonate import ImpersonateTarget
        opts["impersonate"] = ImpersonateTarget("chrome")
    except Exception:
        pass

    info = None
    last: Exception | None = None
    for _ in range(3):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            break
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2)
    if info is None:
        raise last if last else RuntimeError("download audio gagal")
    if info.get("_type") == "playlist" and info.get("entries"):
        info = info["entries"][0]

    media = None
    for name in os.listdir(workdir):
        if name.lower().endswith((".m4a", ".mp3", ".webm", ".opus", ".wav", ".aac")):
            media = os.path.join(workdir, name)
            break
    if media is None:
        raise RuntimeError("Gagal mengunduh audio dari link tersebut")

    caption = " ".join(
        x for x in [info.get("title") or "", info.get("description") or ""] if x
    ).strip()
    return {
        "id": str(info.get("id") or ""),
        "title": (info.get("title") or "").strip(),
        "caption": caption,
        "uploader": info.get("uploader") or info.get("channel") or "",
        "duration": info.get("duration"),
        "webpage_url": info.get("webpage_url") or url,
        "media_path": media,
    }


def gemini_recipe_from_audio(audio_path: str, workdir: str,
                             caption: str, fallback_title: str) -> dict:
    """Kirim audio (mp3) ke LLM -> transkrip + resep terstruktur."""
    import base64

    mp3 = os.path.join(workdir, "audio.mp3")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", audio_path,
             "-ac", "1", "-ar", "16000", "-b:a", "32k", mp3],
            check=True, capture_output=True, timeout=120,
        )
    except Exception:
        mp3 = audio_path
    audio_b64 = base64.b64encode(open(mp3, "rb").read()).decode()
    fmt = "mp3" if mp3.endswith(".mp3") else "m4a"

    prompt = AUDIO_PROMPT.replace("{caption}", (caption or "")[:1500])
    payload = {
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio",
                 "input_audio": {"data": audio_b64, "format": fmt}},
            ],
        }],
    }
    content = _llm_post(payload)
    data = json.loads(content)
    return {
        "title": str(data.get("title") or fallback_title)[:80],
        "cookware": [str(x) for x in (data.get("cookware") or [])][:10],
        "ingredients": [
            {"name": str(i.get("name", "")).strip(),
             "measure": str(i.get("measure", "")).strip()}
            for i in (data.get("ingredients") or [])
            if str(i.get("name", "")).strip()
        ][:30],
        "instructions": [
            {"text": str(s.get("text", "")).strip(), "sub": [], "timers": []}
            for s in (data.get("instructions") or [])
            if str(s.get("text", "")).strip()
        ][:25],
        "transcript": str(data.get("transcript") or ""),
        "engine": "llm-audio:" + (_LAST_LLM_MODEL or OPENAI_MODEL),
    }


LLM_PROMPT = """Kamu adalah parser resep masakan. Gabungkan CAPTION, TEKS DI VIDEO (OCR),
dan TRANSKRIP audio menjadi satu resep yang rapi dalam bahasa Indonesia.

Balas HANYA dengan JSON valid (tanpa markdown) dengan skema:
{
  "title": "judul resep singkat (maks 60 karakter)",
  "cookware": ["alat masak yang disebutkan"],
  "ingredients": [{"name": "nama bahan", "measure": "takaran"}],
  "instructions": [{"text": "satu langkah memasak"}]
}

Aturan:
- Gunakan semua sumber: caption, teks overlay video, dan narasi audio.
- Teks overlay (OCR) sering berisi daftar bahan & takaran yang paling akurat.
- Hanya gunakan informasi dari sumber di atas. Jangan mengarang bahan.
- Jika takaran tidak disebut, kosongkan "measure".
- instructions harus urut dan berupa kalimat perintah singkat.
- cookware hanya alat yang benar-benar disebut.

CAPTION:
{caption}

TEKS DI VIDEO (OCR):
{ocr}

TRANSKRIP:
{transcript}
"""


_LAST_LLM_MODEL = ""


def _llm_models() -> list[str]:
    """Model utama + model cadangan (OPENAI_FALLBACK_MODELS, dipisah koma)."""
    fallbacks = [
        m.strip() for m in os.getenv("OPENAI_FALLBACK_MODELS", "").split(",")
        if m.strip()
    ]
    out = [OPENAI_MODEL] + [m for m in fallbacks if m != OPENAI_MODEL]
    return out


def _llm_post(payload: dict) -> str:
    """POST ke endpoint LLM OpenAI-compatible.

    Kalau provider menolak parameter `response_format` (mis. Gemini atau
    Ollama versi lama), request diulang sekali tanpa parameter itu.
    """
    def _send(pl: dict):
        with httpx.Client(timeout=60) as client:
            return client.post(
                f"{OPENAI_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=pl,
            )

    global _LAST_LLM_MODEL
    last_err = ""

    for model in _llm_models():
        pl = dict(payload)
        pl["model"] = model
        r = _send(pl)
        if r.status_code >= 400 and "response_format" in r.text.lower():
            pl = {k: v for k, v in pl.items() if k != "response_format"}
            r = _send(pl)

        # 503 "high demand" / 429 kuota -> coba ulang sekali
        tries = 0
        while r.status_code in (429, 500, 502, 503, 504) and tries < 1:
            tries += 1
            time.sleep(2)
            r = _send(pl)

        if r.status_code >= 400:
            last_err = f"{model} HTTP {r.status_code}: {r.text[:160]}"
            continue  # coba model cadangan

        data = r.json()
        if isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict) or "choices" not in data:
            last_err = f"{model} respons tak terduga: {str(data)[:160]}"
            continue
        _LAST_LLM_MODEL = model
        return data["choices"][0]["message"]["content"]

    raise RuntimeError(last_err or "LLM tidak tersedia")


def llm_normalize(caption: str, transcript: str, fallback_title: str,
                  ocr_text: str = "") -> dict:
    if not OPENAI_API_KEY:
        return heuristic_normalize(caption, transcript, fallback_title, ocr_text)
    try:
        payload = {
            "model": OPENAI_MODEL,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    # NB: pakai replace(), bukan .format(), karena prompt
                    # berisi contoh JSON dengan kurung kurawal.
                    "content": (
                        LLM_PROMPT
                        .replace("{caption}", caption[:1200])
                        .replace("{ocr}", ocr_text[:1200])
                        .replace("{transcript}", transcript[:2500])
                    ),
                }
            ],
        }
        content = _llm_post(payload)
        data = json.loads(content)
        return {
            "title": (data.get("title") or fallback_title)[:80],
            "cookware": [str(x) for x in (data.get("cookware") or [])][:10],
            "ingredients": [
                {
                    "name": str(i.get("name", "")).strip(),
                    "measure": str(i.get("measure", "")).strip(),
                }
                for i in (data.get("ingredients") or [])
                if str(i.get("name", "")).strip()
            ][:30],
            "instructions": [
                {"text": str(s.get("text", "")).strip(), "sub": [], "timers": []}
                for s in (data.get("instructions") or [])
                if str(s.get("text", "")).strip()
            ][:25],
            "engine": "llm:" + (_LAST_LLM_MODEL or OPENAI_MODEL),
        }
    except Exception as e:  # LLM gagal -> tetap jalan pakai heuristik
        out = heuristic_normalize(caption, transcript, fallback_title, ocr_text)
        out["engine"] = f"heuristic (llm error: {type(e).__name__})"
        return out


# ------------------------------------------------------------------ ENDPOINTS
@app.on_event("startup")
def _preload_models():
    """Muat Whisper + OCR di latar belakang saat server start."""
    import threading

    def _warm():
        try:
            _load_openai_whisper()
            get_ocr()
            print("[warmup] whisper + ocr siap", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warmup] gagal: {type(e).__name__}: {e}", flush=True)

    threading.Thread(target=_warm, daemon=True).start()


@app.get("/health")
def health():
    return {
        "ok": True,
        "whisper_model": WHISPER_MODEL,
        "whisper_loaded": _whisper is not None,
        "llm": (OPENAI_MODEL + " @ " + OPENAI_BASE_URL) if OPENAI_API_KEY else "heuristic (no OPENAI_API_KEY)",
    }


# ------------------------------------------------------------------ NUTRITION
class NutritionRequest(BaseModel):
    title: str = ""
    # [{"name": "Bawang putih", "measure": "5 siung"}]
    ingredients: list[dict] = []
    servings: int = 2


NUTRITION_PROMPT = """Kamu adalah ahli gizi. Hitung ESTIMASI nilai gizi resep ini.

Balas HANYA JSON valid (tanpa markdown):
{{"calories": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0,
  "fiber_g": 0, "sodium_mg": 0, "note": "catatan singkat"}}

Nilai dihitung PER PORSI (resep untuk {servings} porsi).

RESEP: {title}
BAHAN:
{ingredients}
"""

# Tabel gizi per 100 gram: (kata kunci, kkal, protein, karbo, lemak)
NUTRI_TABLE = [
    (("nasi", "rice", "beras"), 130, 2.7, 28, 0.3),
    (("telur", "egg"), 155, 13, 1.1, 11),
    (("ayam", "chicken"), 165, 31, 0, 3.6),
    (("daging", "beef", "sapi", "kambing", "lamb", "pork"), 250, 26, 0, 15),
    (("ikan", "fish", "salmon", "tuna", "udang", "shrimp", "crab",
      "kepiting", "cumi", "seafood"), 120, 20, 0, 4),
    (("tahu", "tofu"), 76, 8, 1.9, 4.8),
    (("tempe", "tempeh"), 193, 19, 9, 11),
    (("tepung", "flour", "terigu", "maizena", "cornstarch"), 364, 10, 76, 1),
    (("gula", "sugar", "susu kental", "condensed"), 387, 0, 100, 0),
    (("minyak", "oil", "margarin", "butter", "mentega"), 800, 0.5, 0.5, 90),
    (("susu", "milk", "cream"), 61, 3.2, 4.8, 3.3),
    (("keju", "cheese"), 402, 25, 1.3, 33),
    (("santan", "coconut milk"), 230, 2.3, 5.5, 24),
    (("roti", "bread", "breadcrumb"), 265, 9, 49, 3.2),
    (("mie", "noodle", "pasta", "spaghetti", "bihun", "kwetiau"), 138, 4.5, 25, 2),
    (("kacang", "peanut", "nut", "almond", "cashew", "lentil"), 400, 22, 30, 20),
    (("kentang", "potato"), 77, 2, 17, 0.1),
    (("jagung", "corn"), 96, 3.4, 21, 1.5),
    (("kelapa", "coconut"), 354, 3.3, 15, 33),
    (("pisang", "banana"), 89, 1.1, 23, 0.3),
    (("mangga", "mango"), 60, 0.8, 15, 0.4),
    (("jeruk", "orange", "lemon", "lime"), 47, 0.9, 12, 0.1),
    (("coklat", "chocolate", "cocoa"), 546, 4.9, 61, 31),
    (("kecap", "soy sauce"), 53, 8, 4.9, 0.6),
    (("garam", "salt"), 0, 0, 0, 0),
    (("air", "water"), 0, 0, 0, 0),
    (("sayur", "vegetable", "bayam", "kangkung", "wortel", "carrot",
      "tomat", "tomato", "bawang", "onion", "cabe", "chili", "pepper",
      "seledri", "timun", "cucumber", "lettuce", "salad", "squash",
      "pumpkin", "labu"), 40, 1.5, 8, 0.3),
]
NUTRI_DEFAULT = (100, 2, 15, 2)


def _grams_of(measure: str) -> float:
    """Perkiraan berat (gram) dari takaran teks: '2 sdm', '500 ml', '1 kg'."""
    m = (measure or "").lower().strip()
    if not m:
        return 100.0
    num = re.search(r"(\d+(?:[.,]\d+)?)", m)
    qty = float(num.group(1).replace(",", ".")) if num else 1.0
    if "kg" in m:
        return qty * 1000
    if "gram" in m or re.search(r"\bgr\b", m):
        return qty
    if "ons" in m:
        return qty * 100
    if "ml" in m or "liter" in m:
        return qty
    if "sdm" in m:
        return qty * 15
    if "sdt" in m:
        return qty * 5
    if "siung" in m or "ruas" in m:
        return qty * 5
    if "lembar" in m:
        return qty * 10
    if "batang" in m:
        return qty * 15
    if "bungkus" in m or "sachet" in m or "pack" in m or "slice" in m:
        return qty * 50
    if "bonggol" in m:
        return qty * 200
    if "buah" in m or "butir" in m or "pcs" in m:
        return qty * 60
    if "piring" in m or "mangkok" in m:
        return qty * 150
    if "ekor" in m:
        return qty * 80
    if "ikat" in m:
        return qty * 100
    if "secukupnya" in m or "sesuai selera" in m:
        return 30
    return qty * 50


def heuristic_nutrition(
    title: str, ingredients: list[dict], servings: int
) -> dict:
    """Estimasi gizi dari tabel bahan (tanpa LLM)."""
    tot = [0.0, 0.0, 0.0, 0.0]  # kkal, protein, karbo, lemak
    for ing in ingredients:
        name = (ing.get("name") or "").lower()
        measure = ing.get("measure") or ""
        row = NUTRI_DEFAULT
        for kws, kc, p, c, f in NUTRI_TABLE:
            if any(k in name for k in kws):
                row = (kc, p, c, f)
                break
        factor = _grams_of(measure) / 100.0
        tot[0] += row[0] * factor
        tot[1] += row[1] * factor
        tot[2] += row[2] * factor
        tot[3] += row[3] * factor
    srv = max(1, servings)
    return {
        "calories": round(tot[0] / srv),
        "protein_g": round(tot[1] / srv, 1),
        "carbs_g": round(tot[2] / srv, 1),
        "fat_g": round(tot[3] / srv, 1),
        "fiber_g": round(tot[2] / srv * 0.1, 1),
        "sodium_mg": round(tot[0] / srv * 1.2),
        "note": "Estimasi dari tabel gizi bahan (tanpa LLM)",
        "source": "heuristic",
    }


def llm_nutrition(
    title: str, ingredients: list[dict], servings: int
) -> dict:
    """Estimasi gizi memakai LLM (OpenAI), fallback ke heuristik."""
    if not OPENAI_API_KEY:
        return heuristic_nutrition(title, ingredients, servings)
    ing_text = "\n".join(
        f"- {i.get('name', '')} {i.get('measure', '')}".strip()
        for i in ingredients
    ) or "(tidak ada daftar bahan)"
    try:
        payload = {
            "model": OPENAI_MODEL,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": NUTRITION_PROMPT.format(
                        servings=max(1, servings),
                        title=title or "(tanpa judul)",
                        ingredients=ing_text[:3000],
                    ),
                }
            ],
        }
        content = _llm_post(payload)
        data = json.loads(content)
        return {
            "calories": round(float(data.get("calories", 0))),
            "protein_g": round(float(data.get("protein_g", 0)), 1),
            "carbs_g": round(float(data.get("carbs_g", 0)), 1),
            "fat_g": round(float(data.get("fat_g", 0)), 1),
            "fiber_g": round(float(data.get("fiber_g", 0)), 1),
            "sodium_mg": round(float(data.get("sodium_mg", 0))),
            "note": str(data.get("note", ""))[:300],
            "source": "llm:" + OPENAI_MODEL,
        }
    except Exception as e:
        out = heuristic_nutrition(title, ingredients, servings)
        out["source"] = f"heuristic (llm error: {type(e).__name__}: {str(e)[:200]})"
        return out


def _ffmpeg_exe() -> str | None:
    """Cari ffmpeg: pakai binary dari paket imageio-ffmpeg, lalu PATH sistem."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("ffmpeg")


def _extract_frames(media_path: str, workdir: str, duration: int, count: int = 4) -> list[str]:
    """Ambil beberapa frame dari video (butuh ffmpeg)."""
    exe = _ffmpeg_exe()
    if not exe or not duration:
        return []
    points = [duration * f for f in (0.12, 0.37, 0.62, 0.87)][:count]
    frames: list[str] = []
    for i, t in enumerate(points):
        out = os.path.join(workdir, f"frame_{i}.jpg")
        try:
            subprocess.run(
                [exe, "-ss", f"{t:.1f}", "-i", media_path, "-frames:v", "1",
                 "-vf", "scale=760:-2", "-q:v", "4", "-y", out],
                capture_output=True, timeout=90,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[frames] gagal: {e}")
            continue
        if os.path.exists(out) and os.path.getsize(out) > 1000:
            frames.append(out)
    return frames


def vision_ocr_text(frames: list[str]) -> str:
    """Baca semua teks yang tampil di video memakai Gemini vision."""
    if not frames or not os.getenv("OPENAI_API_KEY"):
        return ""
    import base64

    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "Ini beberapa frame dari video resep masakan. Tulis ULANG semua teks "
            "yang terlihat di layar (daftar bahan, ukuran, dan langkah memasak) apa "
            "adanya, dipisah baris baru. Jangan menambah bahan yang tidak tertulis."
        ),
    }]
    for f in frames:
        with open(f, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        with httpx.Client(timeout=90) as c:
            r = c.post(
                f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                json={
                    "model": os.getenv("OPENAI_MODEL", "gemini-flash-lite-latest"),
                    "messages": [{"role": "user", "content": content}],
                    "temperature": 0,
                },
            )
        if r.status_code >= 400:
            print(f"[vision] HTTP {r.status_code}: {r.text[:200]}")
            return ""
        return (r.json()["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:  # noqa: BLE001
        print(f"[vision] gagal: {type(e).__name__}: {e}")
        return ""


def _tikwm_resolve(url: str) -> dict[str, Any] | None:
    """Ambil metadata + URL CDN langsung dari TikTok lewat API publik tikwm.

    Menghindari yt-dlp & ffmpeg (hosting serverless tidak punya keduanya).
    """
    if "tiktok.com" not in url.lower():
        return None
    try:
        with httpx.Client(timeout=40, follow_redirects=True) as c:
            r = c.get(
                "https://tikwm.com/api/",
                params={"url": url, "hd": 0},
                headers={"User-Agent": "Mozilla/5.0"},
            )
        d = r.json()
        if d.get("code") != 0 or not d.get("data"):
            print(f"[tikwm] gagal: {d.get('msg')}")
            return None
        data = d["data"]
        play = data.get("play") or data.get("wmplay") or ""
        if not play:
            return None
        author = data.get("author") or {}
        return {
            "title": (data.get("title") or "").strip(),
            "play_url": play,
            "duration": int(data.get("duration") or 0),
            "uploader": author.get("unique_id") or author.get("nickname") or "",
            "webpage_url": url,
        }
    except Exception as e:  # noqa: BLE001
        print(f"[tikwm] error: {type(e).__name__}: {e}")
        return None


def _download_file(url: str, dest: str) -> int:
    """Unduh URL apa pun ke file, kembalikan ukuran (byte)."""
    with httpx.Client(timeout=120, follow_redirects=True) as c:
        with c.stream("GET", url, headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            size = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(65536):
                    f.write(chunk)
                    size += len(chunk)
    return size


@app.post("/nutrition")
def nutrition(req: NutritionRequest):
    """Estimasi nilai gizi per porsi (LLM atau tabel heuristik)."""
    data = llm_nutrition(req.title, req.ingredients, req.servings)
    data["per_serving"] = True
    data["servings"] = max(1, req.servings)
    return data


@app.post("/extract")
def extract(req: ExtractRequest):
    started = time.time()
    workdir = tempfile.mkdtemp(prefix="resepin_")
    try:
        # ---- jalur serverless: TikTok via tikwm (tanpa yt-dlp/ffmpeg) ----
        if os.getenv("TIKTOK_RESOLVER", "tikwm") == "tikwm":
            tk = _tikwm_resolve(req.url)
            if tk:
                if tk["duration"] and tk["duration"] > MAX_AUDIO_SECONDS:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Durasi video {tk['duration']}s melebihi batas "
                               f"{MAX_AUDIO_SECONDS}s",
                    )
                media_path = os.path.join(workdir, "video.mp4")
                try:
                    size = _download_file(tk["play_url"], media_path)
                except Exception as e:  # noqa: BLE001
                    raise HTTPException(
                        status_code=422,
                        detail=f"Gagal mengunduh video dari TikTok: "
                               f"{type(e).__name__}: {e}",
                    )
                tr = transcribe_api(media_path) if req.transcribe else None
                transcript = tr["text"] if tr else ""
                engine_tr = tr["engine"] if tr else "none"
                title_seed = tk["title"][:120] or "Resep dari video"
                ocr_text = ""
                frames: list[str] = []
                if os.getenv("VISION_OCR", "1") == "1":
                    frames = _extract_frames(media_path, workdir, tk["duration"])
                    ocr_text = vision_ocr_text(frames)
                    print(f"[vision] frame: {len(frames)} | teks: {len(ocr_text)} char")
                merged = llm_normalize(tk["title"], transcript, title_seed, ocr_text)
                return {
                    "title": merged["title"],
                    "cookware": merged["cookware"],
                    "ingredients": merged["ingredients"],
                    "instructions": merged["instructions"],
                    "caption": tk["title"][:4000],
                    "ocr_text": ocr_text[:4000],
                    "ocr_frames": len(frames),
                    "transcript": transcript[:8000],
                    "language": "id",
                    "uploader": tk["uploader"],
                    "source_url": tk["webpage_url"],
                    "engine": merged["engine"],
                    "transcribe_engine": engine_tr,
                    "elapsed_seconds": round(time.time() - started, 1),
                    "timings": {
                        "download_s": round(time.time() - started, 1),
                        "whisper_ocr_s": 0,
                        "llm_s": 0,
                        "duration_s": tk["duration"],
                        "media_mb": round(size / 1e6, 1),
                    },
                }

        if LIGHT_MODE:
            # ---- jalur ringan: audio -> LLM (tanpa Whisper/OCR) ----
            meta = _download_audio_only(req.url, workdir)
            duration = meta.get("duration") or 0
            if duration and duration > MAX_AUDIO_SECONDS:
                raise HTTPException(
                    status_code=422,
                    detail=f"Durasi video {duration}s melebihi batas "
                           f"{MAX_AUDIO_SECONDS}s",
                )
            res = gemini_recipe_from_audio(
                meta["media_path"], workdir,
                meta["caption"], meta["title"] or "Resep dari video",
            )
            return {
                "title": res["title"],
                "cookware": res["cookware"],
                "ingredients": res["ingredients"],
                "instructions": res["instructions"],
                "caption": meta["caption"][:4000],
                "ocr_text": "",
                "ocr_frames": 0,
                "transcript": res["transcript"][:8000],
                "language": "id",
                "uploader": meta["uploader"],
                "source_url": meta["webpage_url"],
                "engine": res["engine"],
                "transcribe_engine": "llm-audio",
                "elapsed_seconds": round(time.time() - started, 1),
                "timings": {
                    "download_s": round(time.time() - started, 1),
                    "whisper_ocr_s": 0,
                    "llm_s": round(time.time() - started, 1),
                    "duration_s": duration,
                },
            }

        try:
            meta = download_audio_and_caption(req.url, workdir)
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail=f"Gagal mengunduh video: {type(e).__name__}: {e}",
            )

        if meta["duration"] and meta["duration"] > MAX_AUDIO_SECONDS:
            raise HTTPException(
                status_code=422,
                detail=f"Durasi video {meta['duration']}s melebihi batas "
                f"{MAX_AUDIO_SECONDS}s",
            )

        # Kalau API transkripsi dikonfigurasi (hosting CPU kecil), pakai itu.
        api_tr = transcribe_api(meta["audio_path"]) if req.transcribe else None
        if api_tr is not None:
            ocr_res = {"text": "", "frames": 0}
            if req.ocr and meta.get("media_path") and os.getenv("DISABLE_OCR", "0") != "1":
                try:
                    ocr_res = ocr_video(meta["media_path"], workdir, 30)
                except Exception as e:  # OCR tidak terpasang di hosting ringan
                    print(f"[ocr] dilewati: {type(e).__name__}: {e}")
            merged = llm_normalize(
                meta["caption"], api_tr["text"],
                meta["title"] or "Resep dari video", ocr_res.get("text", ""),
            )
            return {
                "title": merged["title"],
                "cookware": merged["cookware"],
                "ingredients": merged["ingredients"],
                "instructions": merged["instructions"],
                "caption": meta["caption"][:4000],
                "ocr_text": ocr_res.get("text", "")[:4000],
                "ocr_frames": ocr_res.get("frames", 0),
                "transcript": api_tr["text"][:8000],
                "language": api_tr["language"],
                "uploader": meta["uploader"],
                "source_url": meta["webpage_url"],
                "engine": merged["engine"],
                "transcribe_engine": api_tr["engine"],
                "elapsed_seconds": round(time.time() - started, 1),
            }

        # Transkrip (Whisper) dan OCR frame dijalankan PARALEL supaya
        # import tidak memakan 3+ menit. Video panjang memakai model
        # Whisper lebih kecil + frame OCR lebih sedikit agar tetap cepat.
        duration = meta.get("duration") or 0
        long_video = duration > 90
        tr_model = "base" if long_video else None
        max_frames = 20 if long_video else 40
        t_dl = time.time() - started

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tr = (
                pool.submit(transcribe_audio, meta["audio_path"], tr_model)
                if req.transcribe else None
            )
            f_oc = (
                pool.submit(ocr_video, meta["media_path"], workdir, max_frames)
                if req.ocr and meta.get("media_path") else None
            )
            tr = f_tr.result() if f_tr else {
                "text": "", "language": "", "engine": "skipped"
            }
            # teks yang menempel di video (overlay) -> sumber utama bila tanpa caption
            ocr_res = f_oc.result() if f_oc else {"text": "", "frames": 0}

        t_ai = time.time() - started
        merged = llm_normalize(
            meta["caption"], tr["text"], meta["title"] or "Resep dari video",
            ocr_res.get("text", ""),
        )
        t_end = time.time() - started

        return {
            "title": merged["title"],
            "cookware": merged["cookware"],
            "ingredients": merged["ingredients"],
            "instructions": merged["instructions"],
            "caption": meta["caption"][:4000],
            "ocr_text": ocr_res.get("text", "")[:4000],
            "ocr_frames": ocr_res.get("frames", 0),
            "transcript": tr["text"][:8000],
            "language": tr["language"],
            "uploader": meta["uploader"],
            "source_url": meta["webpage_url"],
            "engine": merged["engine"],
            "transcribe_engine": tr.get("engine", ""),
            "elapsed_seconds": round(time.time() - started, 1),
            "timings": {
                "download_s": round(t_dl, 1),
                "whisper_ocr_s": round(t_ai - t_dl, 1),
                "llm_s": round(t_end - t_ai, 1),
                "duration_s": duration,
            },
        }
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - selalu beri pesan yang bisa dibaca app
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=422,
            detail=f"Gagal memproses video: {type(e).__name__}: {e}",
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
