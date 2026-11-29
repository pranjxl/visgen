# %% [markdown]
# # visgen — Phase 2: build the search index (run on Kaggle, GPU T4, Internet ON)
#
# What this notebook does:
# 1. Downloads DiffusionDB 2M metadata (CC0 licence) and filters out NSFW images/prompts.
# 2. Downloads a few image parts, keeps the filtered images, saves 512px WebP thumbnails.
# 3. Embeds every image with CLIP ViT-B/32 on the GPU.
# 4. Exports CLIP's *text* encoder to an int8 ONNX file so the website can embed
#    search queries on a tiny CPU host without PyTorch.
# 5. Checks the ONNX encoder matches PyTorch and runs a few sample searches.
#
# Output (in /kaggle/working): visgen_index.zip  ->  download it from the Output tab.

# %%
# Kaggle already has torch, transformers, pandas, pillow and huggingface_hub.
# !pip install -q onnx onnxruntime   (the .ipynb version runs this line)

# %%
import json
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

# ---------------- settings ----------------
TARGET_IMAGES = 40_000        # how many images end up in the index
PARTS_TO_TRY = 80             # DiffusionDB 2M has 2,000 parts of 1,000 images each
MAX_PER_PROMPT = 2            # many prompts were run several times; keep variety
NSFW_IMAGE_MAX = 0.15         # 0..1 from LAION's detector; 2.0 means already flagged
NSFW_PROMPT_MAX = 0.15        # 0..1 from Detoxify
THUMB_MAX_SIDE = 512
THUMB_QUALITY = 80
CLIP_MODEL = "openai/clip-vit-base-patch32"
BATCH_SIZE = 256
SEED = 42

OUT = Path(os.environ.get("VISGEN_OUT", "/kaggle/working/visgen_index"))
WORK = Path(os.environ.get("VISGEN_WORK", "/tmp/visgen_work"))


# %% [markdown]
# ## ONNX text encoder export (also used by the local test suite)

# %%
def export_text_encoder(model, out_dir, quantize=True):
    """Export CLIP's text tower + projection as ONNX: input_ids -> L2-normalised embedding.

    Single queries are encoded without padding at runtime, so only input_ids is needed.
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class TextEncoder(torch.nn.Module):
        def __init__(self, clip):
            super().__init__()
            self.text_model = clip.text_model
            self.text_projection = clip.text_projection

        def forward(self, input_ids):
            pooled = self.text_model(input_ids=input_ids).pooler_output
            emb = self.text_projection(pooled)
            return emb / emb.norm(dim=-1, keepdim=True)

    wrapper = TextEncoder(model).eval().cpu()
    dummy = torch.randint(1, 100, (1, 8), dtype=torch.long)
    fp32_path = out_dir / "text_encoder_fp32.onnx"
    kwargs = dict(
        input_names=["input_ids"],
        output_names=["text_embeds"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "text_embeds": {0: "batch"}},
        opset_version=17,
    )
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, (dummy,), str(fp32_path), dynamo=False, **kwargs)
        except TypeError:  # older torch without the dynamo argument
            torch.onnx.export(wrapper, (dummy,), str(fp32_path), **kwargs)

    final = out_dir / "text_encoder.onnx"
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(final), weight_type=QuantType.QInt8)
        fp32_path.unlink()
    else:
        fp32_path.rename(final)
    return final, wrapper


def onnx_matches_torch(onnx_path, wrapper, id_batches, min_cosine=0.98):
    """Return the worst cosine similarity between ONNX and PyTorch outputs."""
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    worst = 1.0
    for ids in id_batches:
        arr = np.asarray([ids], dtype=np.int64)
        got = sess.run(None, {"input_ids": arr})[0][0]
        with torch.no_grad():
            want = wrapper(torch.from_numpy(arr)).numpy()[0]
        worst = min(worst, float(np.dot(got, want) / (np.linalg.norm(got) * np.linalg.norm(want))))
    assert worst >= min_cosine, f"ONNX encoder differs from PyTorch (cosine {worst:.4f})"
    return worst


# %% [markdown]
# ## Pipeline

# %%
def pick_rows():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    meta_path = hf_hub_download("poloclub/diffusiondb", "metadata.parquet", repo_type="dataset")
    df = pd.read_parquet(meta_path)
    print(f"metadata rows: {len(df):,}")

    df = df[(df.image_nsfw <= NSFW_IMAGE_MAX) & (df.prompt_nsfw <= NSFW_PROMPT_MAX)]
    df = df[df.prompt.str.len().between(10, 500)]
    print(f"after NSFW + length filter: {len(df):,}")

    rng = random.Random(SEED)
    parts = sorted(df.part_id.unique())
    rng.shuffle(parts)
    parts = parts[:PARTS_TO_TRY]
    df = df[df.part_id.isin(parts)]
    df = df.groupby("prompt", group_keys=False).head(MAX_PER_PROMPT)
    df = df.sample(frac=1, random_state=SEED).head(TARGET_IMAGES)
    print(f"selected {len(df):,} images from {df.part_id.nunique()} parts")
    return df


def extract_thumbnails(df):
    from huggingface_hub import hf_hub_download
    from PIL import Image

    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    wanted = df.groupby("part_id").image_name.apply(set).to_dict()
    sizes = {}

    for n, (part_id, names) in enumerate(sorted(wanted.items()), 1):
        t = time.time()
        zpath = hf_hub_download(
            "poloclub/diffusiondb", f"images/part-{part_id:06d}.zip",
            repo_type="dataset", cache_dir=str(WORK),
        )
        with zipfile.ZipFile(zpath) as zf:
            for name in names:
                try:
                    with zf.open(name) as fh:
                        im = Image.open(fh).convert("RGB")
                except KeyError:
                    continue
                im.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE))
                stem = Path(name).stem
                im.save(img_dir / f"{stem}.webp", "WEBP", quality=THUMB_QUALITY, method=4)
                sizes[name] = im.size
        shutil.rmtree(WORK, ignore_errors=True)  # keep the disk small
        WORK.mkdir(parents=True, exist_ok=True)
        print(f"part {n}/{len(wanted)} ({part_id}): {len(names)} images in {time.time() - t:.0f}s")

    df = df[df.image_name.isin(sizes)].copy()
    df["file"] = df.image_name.map(lambda n: f"images/{Path(n).stem}.webp")
    df["thumb_w"] = df.image_name.map(lambda n: sizes[n][0])
    df["thumb_h"] = df.image_name.map(lambda n: sizes[n][1])
    return df.reset_index(drop=True)


def embed_images(df, model, processor, device):
    import torch
    from PIL import Image

    out = np.zeros((len(df), model.config.projection_dim), dtype=np.float32)
    for start in range(0, len(df), BATCH_SIZE):
        batch = df.file.iloc[start:start + BATCH_SIZE]
        images = [Image.open(OUT / f).convert("RGB") for f in batch]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast(device_type=device, enabled=device == "cuda"):
            feats = model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):  # newer transformers may return an output object
            feats = feats.image_embeds if hasattr(feats, "image_embeds") else feats.pooler_output
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        out[start:start + len(batch)] = feats.cpu().numpy()
        if (start // BATCH_SIZE) % 20 == 0:
            print(f"embedded {start + len(batch):,}/{len(df):,}")
    return out


def sample_searches(emb, df, onnx_path, tokenizer_path, queries):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.no_padding()
    tok.enable_truncation(77)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for q in queries:
        ids = np.asarray([tok.encode(q.lower()).ids], dtype=np.int64)
        v = sess.run(None, {"input_ids": ids})[0][0]
        top = np.argsort(-(emb @ v))[:3]
        print(f"\n{q!r}")
        for i in top:
            print(f"   {float(emb[i] @ v):.3f}  {df.prompt.iloc[i][:90]}")


def main():
    import torch
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizerFast

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    df = pick_rows()
    df = extract_thumbnails(df)

    # "eager" attention exports to ONNX correctly; the default SDPA path drifted (cosine ~0.88).
    model = CLIPModel.from_pretrained(CLIP_MODEL, attn_implementation="eager").to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    emb = embed_images(df, model, processor, device)
    np.save(OUT / "embeddings.npy", emb.astype(np.float16))

    cols = ["image_name", "prompt", "seed", "step", "cfg", "sampler", "width", "height",
            "file", "thumb_w", "thumb_h"]
    df[cols].to_parquet(OUT / "metadata.parquet", index=False)

    # Text encoder for the website
    enc_dir = OUT / "text_encoder"
    tokenizer = CLIPTokenizerFast.from_pretrained(CLIP_MODEL)
    enc_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(enc_dir / "tokenizer.json"))
    # FP32 export; scripts/shrink_text_encoder.py makes smaller weight-only versions later.
    onnx_path, wrapper = export_text_encoder(model.float().cpu(), enc_dir, quantize=False)
    test_prompts = ["a castle on a hill at sunset", "portrait of a cyberpunk woman, neon", "a cute cat"]
    worst = onnx_matches_torch(onnx_path, wrapper, [tokenizer(p)["input_ids"] for p in test_prompts])
    print(f"ONNX vs PyTorch worst cosine: {worst:.4f}")

    manifest = {
        "dataset": "poloclub/diffusiondb (2M, CC0 1.0)",
        "clip_model": CLIP_MODEL,
        "dim": int(emb.shape[1]),
        "count": int(len(df)),
        "embeddings": "embeddings.npy (float16, L2-normalised, row i = metadata row i)",
        "nsfw_max": {"image": NSFW_IMAGE_MAX, "prompt": NSFW_PROMPT_MAX},
        "onnx_cosine_vs_torch": round(worst, 4),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    sample_searches(emb.astype(np.float32), df, onnx_path, enc_dir / "tokenizer.json",
                    ["a castle on a hill at sunset", "astronaut riding a horse", "a bowl of ramen, studio photo"])

    archive = shutil.make_archive(str(OUT), "zip", OUT)
    shutil.rmtree(OUT)  # keep only the zip so the Output tab has a single file
    print(f"\nDone: {archive} ({Path(archive).stat().st_size / 1e9:.2f} GB)")


# %%
if __name__ == "__main__" and not os.environ.get("VISGEN_SKIP_MAIN"):
    main()
