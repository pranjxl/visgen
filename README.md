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
| 1 | Generation: Cloudflare client, quota counter, Pollinations + AI Horde fallbacks, `/api/generate`, save results | 6 | Done |
| 2 | Dataset + embeddings: DiffusionDB (CC0), CLIP on Kaggle, int8 ONNX text encoder | 7 | Done |
| 3 | Search backend: pgvector table, `/api/search`, "find similar", pagination | 5 | Done |
| 4 | Frontend: masonry grid, infinite scroll, detail page, copy prompt, Generate page, likes/history | 9 | Done |
| 5 | Index growth: new generations embedded and added to search | 3 | Built, needs your check |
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

## Phase 2: Search index

Dataset: [DiffusionDB 2M](https://huggingface.co/datasets/poloclub/diffusiondb), CC0 1.0. Images and prompts with an
NSFW score above 0.15 are dropped, and at most 2 images are kept per prompt.

### 1. Build the index on Kaggle

1. kaggle.com → Create → New Notebook → File → Import Notebook → `scripts/kaggle_build_index.ipynb`.
2. Settings: **Accelerator: GPU T4 x1**, **Internet: on** (needs a phone-verified Kaggle account).
3. Run all. It takes roughly 30-60 minutes and prints sample searches at the end.
4. Download `visgen_index.zip` from the Output panel.

The zip contains `images/*.webp`, `embeddings.npy` (float16, L2-normalised CLIP ViT-B/32), `metadata.parquet`,
`manifest.json`, and `text_encoder/` (`text_encoder.onnx` int8 + `tokenizer.json`).

### 2. Use it locally

```bash
pip install -r requirements.txt
# unzip into data/visgen_index/  (gitignored)
python manage.py migrate
python manage.py import_dataset          # copies thumbnails to media/dataset/ and creates DB rows
python manage.py search_index "a castle on a hill at sunset"
```

The website never loads PyTorch. Queries are encoded with onnxruntime + tokenizers, which fits a 512 MB host.
Phase 3 moves the vectors into pgvector (see below).

### Shrink the text encoder (do this before deploying)

The FP32 encoder needs about 400 MB of RAM, too much for a 512 MB host next to Django.

```bash
pip install onnx onnx_ir psutil
python scripts/shrink_text_encoder.py data/visgen_index
```

It builds weight-only quantized candidates (activations stay FP32, unlike dynamic INT8, which dropped
cosine to about 0.89) and prints size, RAM, speed, cosine and top-10 overlap vs FP32 on real prompts.
Pick the smallest with min cosine >= 0.99 and overlap >= 0.9. Rename the FP32 file to
`text_encoder_fp32.onnx` as a backup, then copy the chosen candidate to `text_encoder.onnx`.

## Phase 3: Vector search

Vectors live in `search.ImageEmbedding` (`vector(512)`), with an HNSW cosine index on Postgres.
Without `DATABASE_URL`, SQLite is used and search falls back to NumPy brute force (fine for development).

### Set up Neon (free: 1 GB per project, no card)

1. Create a project at neon.com and copy the connection string (with `?sslmode=require`).
2. Put it in `.env` as `DATABASE_URL=...`.
3. Load everything:

```bash
python manage.py migrate            # creates the vector extension, table and HNSW index
python manage.py import_dataset --no-copy   # thumbnails are already in media/dataset/
python manage.py load_embeddings    # drops the index, bulk-loads, rebuilds it once
python manage.py search_index "a castle on a hill at sunset"
```

Expect roughly 200-250 MB used in Neon for 40k images.

### API

| Endpoint | Returns |
|---|---|
| `GET /api/search?q=castle+at+sunset&page=1` | 30 results per page, up to 10 pages; empty `q` lists newest |
| `GET /api/images/<id>` | prompt, size, model, seed, source |
| `GET /api/images/<id>/similar?page=1` | images closest to that image's CLIP vector |

Each result has `id`, `url`, `prompt`, `width`, `height`, `source`, `provider` and (for searches) `score`.
`hnsw.ef_search` is raised per query so deep pages still return full results.

## Phase 4: Frontend

Django templates + HTMX + Tailwind, all served from `static/` (no CDNs).

| Page | What it does |
|---|---|
| `/` | Hero search, example chips, masonry grid with infinite scroll (HTMX `intersect`) |
| `/?q=...` | Semantic results; link to generate the query if nothing fits |
| `/image/<id>/` | Full image, prompt, Copy prompt, Generate with this prompt, Like, Download, similar images |
| `/generate/` | Prompt box, Surprise me, elapsed timer, result card, saved-image fallback |
| `/likes/`, `/history/` | Per-visitor likes and generations, stored in the session (no login) |

Generated images get a 512px WebP thumbnail for the grid. For images made before Phase 4:

```bash
python manage.py migrate
python manage.py make_thumbnails
```

### Changing styles

`static/css/app.css` is prebuilt and committed, so deploys don't need Node. If you add or change
Tailwind classes in templates:

```bash
cd frontend
npm install        # once
npm run build      # or: npm run watch
```

## Phase 5: New images join the search index

Embedding needs PyTorch, which would not fit next to the website in 512 MB. So it runs as a
**separate job**, and the website never imports torch:

- **Locally:** run `embed_pending` yourself, or leave it running with `--loop`.
- **After deploy:** each generation sends a `repository_dispatch` to GitHub, and
  `.github/workflows/embed-images.yml` embeds the image on a free runner and writes the vector to Neon.
  A 6-hourly schedule catches anything missed. This activates in Phase 6.

The job uses the same model, processor and eager attention as the Kaggle notebook, and embeds the
512px WebP thumbnail like the dataset did, so new vectors are comparable with the 40k dataset vectors.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip if you already have torch
pip install -r requirements-embed.txt
python manage.py migrate
python manage.py check_embedder -n 32        # re-embeds dataset images; should print >= 0.99
python manage.py embed_pending               # embeds every image without a vector
python manage.py embed_pending --loop        # keep watching for new generations (Ctrl+C to stop)
```

Images that cannot be opened are marked with `embed_error` and skipped; retry them with `--retry-failed`.
