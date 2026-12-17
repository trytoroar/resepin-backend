# Resepin Backend (Vercel serverless)

Ekstraksi resep dari TikTok tanpa yt-dlp/ffmpeg:
1. `tikwm.com` -> metadata + URL CDN
2. unduh video (mp4) langsung dari CDN TikTok
3. Groq Whisper (`whisper-large-v3-turbo`) -> transkrip
4. Gemini (`gemini-flash-lite-latest`) -> judul/bahan/langkah

## Endpoint
- `GET /health`
- `POST /extract`  { "url": "..." }
- `POST /nutrition` { ... }

## Env wajib
| Key | Nilai |
|---|---|
| `OPENAI_API_KEY` | kunci Gemini |
| `OPENAI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `OPENAI_MODEL` | `gemini-flash-lite-latest` |
| `TRANSCRIBE_API_KEY` | kunci Groq |
| `TRANSCRIBE_API_URL` | `https://api.groq.com/openai/v1` |
| `DISABLE_OCR` | `1` |
