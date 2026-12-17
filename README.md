# Resepin Backend (mode ringan)

FastAPI untuk ekstraksi resep dari video TikTok/YouTube + estimasi gizi.
- Transkripsi: Groq Whisper API (`whisper-large-v3-turbo`)
- Normalisasi resep: Gemini (`gemini-flash-lite-latest`)

## Endpoint
- `GET /health`
- `POST /extract`  { "url": "..." }
- `POST /nutrition` { "title": "...", "ingredients": [...], "servings": 4 }

## Deploy Render (free)
- Runtime: Docker
- Dockerfile: `Dockerfile.light`
- Health check: `/health`
- Env wajib: `OPENAI_API_KEY` (Gemini), `TRANSCRIBE_API_KEY` (Groq)
