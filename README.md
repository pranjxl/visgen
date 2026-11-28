# visgen

A Lexica-style web app: search AI-generated images by meaning (CLIP + vector search) and generate new ones for free (Cloudflare Workers AI → Pollinations → AI Horde → saved gallery).

Made by Pranjal Singh.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in values
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000 and check http://127.0.0.1:8000/health/ returns `{"status": "ok"}`.
Run the tests with `python manage.py test`.

## Architecture

| Part | Choice |
|---|---|
| Web app | Django + templates + HTMX + Tailwind |
| Generation | Cloudflare Workers AI (FLUX.1 schnell) → Pollinations → AI Horde → saved gallery |
| Search embeddings | CLIP; image vectors computed once on Kaggle/Colab |
| Query embedding | Quantized ONNX CLIP text encoder on CPU (fits a 512 MB host) |
| Vector search | pgvector in free hosted Postgres (Neon or Supabase) |
| Images | Cloudflare R2 free tier |
| Hosting | Render free web service + uptime pinger on `/health/` |

## Apps

- `generate/`: provider clients, fallback chain, daily quota counter, `/api/generate`
- `gallery/`: image + prompt models, gallery pages, health check
- `search/`: query embedding, `/api/search`, "find similar"
- `scripts/`: dataset ingest and embedding jobs (run on Kaggle/Colab)

## Phases

| # | Phase | Hours | Status |
|---|---|---|---|
| 0 | Setup: project skeleton, settings from env, base layout, health check | 2 | Done |
| 1 | Generation: Cloudflare client, quota counter, Pollinations + AI Horde fallbacks, `/api/generate`, save results | 6 | Built, needs live test |
| 2 | Dataset + embeddings: pick a licensed dataset (30-50k images), CLIP on Kaggle, export ONNX text encoder | 7 | |
| 3 | Search backend: pgvector table, `/api/search`, "find similar", pagination | 5 | |
| 4 | Frontend: masonry grid, infinite scroll, detail page, copy prompt, Generate page, likes/history | 9 | |
| 5 | Index growth: new generations embedded and added to search | 3 | |
| 6 | Deployment: Render, Neon/Supabase, R2, uptime monitor, secrets | 5 | |
| 7 | Hardening: rate limits, prompt safety filter, error states, demo GIF | 5 | |
| | **Total** | **~42** | |

## Phase 1: Generation

The chain runs in order and stops at the first success:

1. **Cloudflare Workers AI** (FLUX.1 schnell): skipped if not configured, past `CLOUDFLARE_DAILY_IMAGE_CAP`, or out of quota for the day.
2. **Pollinations**: anonymous legacy endpoint (about 1 request per 15 s), or the keyed `gen.pollinations.ai` endpoint if `POLLINATIONS_API_KEY` is set.
3. **AI Horde**: volunteer GPUs, 512x512, waits up to `AI_HORDE_MAX_WAIT_SECONDS`.
4. **Saved gallery**: returns HTTP 503 with existing images so the page never looks broken.

Daily counts are stored per provider per UTC day in `DailyUsage` (visible in `/admin/`).

### Try it

```bash
python manage.py migrate
python manage.py try_provider "a red fox in snow, watercolor" --provider cloudflare
python manage.py try_provider "a red fox in snow, watercolor" --provider pollinations
python manage.py try_provider "a red fox in snow, watercolor" --provider horde
python manage.py try_provider "a red fox in snow, watercolor"      # full chain
python manage.py runserver   # then open /generate/
```

API:

```bash
curl -X POST http://127.0.0.1:8000/api/generate -H "Content-Type: application/json" -d '{"prompt": "a red fox in snow"}'
```

Response: `{"image": {...}, "attempts": [...]}` with status 200, or `{"error", "attempts", "samples"}` with status 503.
