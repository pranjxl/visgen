# visgen

**Search 40,000 AI-generated images by meaning, and generate new ones, on a completely free stack.**

Live: **https://visgen.onrender.com** (free hosting: the first visit after a quiet spell can take a few seconds)

![visgen demo](docs/demo.gif)

Type what you want to see, like *"castle on a hill at sunset"*, and visgen finds images whose *content*
matches, even when the original prompt used different words. Open any image to copy its prompt, find
visually similar images, or generate a new image from it.

## Features

- **Semantic search** over 40k Stable Diffusion images (DiffusionDB, CC0) with CLIP embeddings and pgvector
- **Find similar**: nearest neighbours of any image, with infinite scroll
- **Generate** with FLUX.1 schnell through a free-provider fallback chain
  (Cloudflare Workers AI → Pollinations → AI Horde → saved gallery), so the button never dead-ends
- **New images join the search index** automatically through a GitHub Actions embedding job
- Copy prompt, likes and history per visitor (no login), mobile-friendly masonry grid
- Rate limits, a prompt safety filter, and friendly error pages

## How it works

```
Browser ──> Render (Django + gunicorn, 512 MB) ──> Neon Postgres + pgvector (HNSW cosine index)
   │              │  └─ CLIP text encoder: ONNX, 8-bit weights, onnxruntime (no PyTorch)
   │              └─ after each generation: repository_dispatch ──> GitHub Actions
   │                                                                 (CLIP image encoder, PyTorch)
   └──────────────> Hugging Face dataset repo (all images, public URLs)
```

1. **Offline (Kaggle GPU):** filter DiffusionDB for safety, make 512px WebP thumbnails, embed every image
   with CLIP ViT-B/32, and export CLIP's text tower to ONNX.
2. **Query time:** the search text is embedded on the server's CPU and matched against the image vectors
   with an HNSW index in Postgres.
3. **Generation:** providers are tried in order with daily quota tracking; each new image is stored on
   Hugging Face and then embedded by a separate job, so it becomes searchable within minutes.

## Engineering decisions

| Problem | Decision | Result |
|---|---|---|
| CLIP's FP32 text encoder needs ~400 MB RAM; the free host has 512 MB | Weight-only 8-bit quantization (activations stay FP32) after dynamic INT8 drifted (cosine 0.89) | 0.9996 min cosine, 0.984 top-10 overlap vs FP32 on 205 real prompts; RAM 297 → 193 MB |
| ONNX export drifted from PyTorch | Export with eager attention instead of SDPA | Exact match (cosine 1.0000) |
| Embedding new images needs PyTorch, which would not fit next to the website | Separate job: GitHub Actions runner triggered per generation, plus a 6-hourly safety net | Web process never imports torch; new vectors match the Kaggle ones exactly (cosine 1.0000) |
| Vector search on a free database | pgvector HNSW in Neon (1 GB free); index dropped during the bulk load and built once after | 40k vectors loaded into Neon, index built in 21 s; ~3 ms per warm query (measured locally) |
| Free image storage without a card | Public Hugging Face dataset repo, 256 shard folders (<10k files per folder) | No bandwidth cap; image URLs built without loading the HF client |
| Free GPUs are unreliable | Provider fallback chain with per-day caps and quota detection | Generation degrades gracefully instead of failing |
| Free tiers sleep | Uptime pings on a DB-free `/health/`, encoder warmed at boot | Site stays up without burning Neon's compute hours |

Measured locally with production settings: about 300 MB for the worker, about 14 ms for a warm search page.

## Tech stack

Django 5 · HTMX · Tailwind · PostgreSQL + pgvector (Neon) · CLIP ViT-B/32 · ONNX Runtime ·
PyTorch / transformers (offline jobs only) · Cloudflare Workers AI (FLUX.1 schnell) · Hugging Face Hub ·
Render · GitHub Actions · Kaggle

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # fill in what you need
python manage.py migrate
python manage.py runserver
```

Without a `DATABASE_URL` it uses SQLite (search falls back to NumPy). Building the index, deploying and every
phase of the build are documented step by step in [docs/BUILD_LOG.md](docs/BUILD_LOG.md).

```bash
python manage.py test        # 59 tests; external services are faked
```

## Project layout

```
config/      settings, URLs, gunicorn and Render config live at the repo root
gallery/     image model, pages, likes/history, rate limits, Hugging Face storage
generate/    provider clients, fallback chain, prompt safety filter
search/      text encoder, pgvector search, API, embedding job commands
scripts/     Kaggle index builder, encoder shrinker, demo recorder
.github/     embedding workflow
```

## Credits

Images and prompts from [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb) (CC0 1.0).
CLIP by OpenAI. FLUX.1 schnell by Black Forest Labs.

Made by Pranjal Singh.
