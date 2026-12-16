# Ai-to-Humanize

Self-hosted, Dockerized article and document humanizer built with FastAPI.

## Features

- **Hidden Character & Watermark Removal:** Strips invisible zero-width Unicode characters and normalizes non-breaking spaces and smart quotes.
- **AI Phrase Replacement:** Replaces common AI clichés and stiff transitions with natural phrasing.
- **Tone Presets:** `academic`, `editorial`, `business`, and `casual` registers with adjustable transformation strength (`0–100%`).
- **Rhythm & Word Parity Controls:** Optional sentence-length variation and exact 1-to-1 word-count parity mode.
- **Document Support:** Supports plain text, `.txt`, `.md`, `.tex`, and in-place `.docx` processing.

## Run with Docker

```bash
docker compose up -d --build
```

Open `http://localhost:8000` in your browser.

## API Endpoints

- `GET /api/health` — Health check
- `POST /api/humanize` — Humanize JSON text payload
- `POST /api/humanize/file` — Upload and humanize `.txt`, `.md`, `.tex`, or `.docx`
- `GET /docs` — Interactive OpenAPI (Swagger) documentation
