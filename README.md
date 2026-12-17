# Resepin Backend (Vercel serverless)

Ekstraksi resep dari video TikTok + estimasi gizi. **Tanpa yt-dlp, tanpa ffmpeg sistem,
tanpa Whisper lokal** — semua lewat API gratis sehingga bisa jalan di Vercel Hobby.

## Alur
1. `tikwm.com/api` → metadata + URL CDN video TikTok
2. unduh mp4 dari CDN
3. frame video (ffmpeg dari paket `imageio-ffmpeg`) → Gemini vision → teks di layar
4. Groq Whisper `whisper-large-v3-turbo` → transkrip audio
5. Gemini `gemini-flash-lite-latest` → judul / bahan / langkah

## Endpoint
- `GET /health`
- `POST /extract`   `{ "url": "https://vt.tiktok.com/XXXX/" }`
- `POST /nutrition` `{ "title": "...", "ingredients": [...], "servings": 4 }`

## Deploy
- Runtime: Vercel Hobby (gratis, tanpa kartu)
- Root: repo ini, entry `api/index.py`, rewrite via `vercel.json`

## Environment variables
| Key | Nilai |
|---|---|
| `OPENAI_API_KEY` | kunci Gemini |
| `OPENAI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `OPENAI_MODEL` | `gemini-flash-lite-latest` |
| `TRANSCRIBE_API_KEY` | kunci Groq |
| `TRANSCRIBE_API_URL` | `https://api.groq.com/openai/v1` |
| `TRANSCRIBE_API_MODEL` | `whisper-large-v3-turbo` |
| `DISABLE_OCR` | `1` |
| `VISION_OCR` | `1` (opsional, default aktif) |

## Lokal
```bash
pip install -r requirements.txt
uvicorn app:app --port 8002
```
