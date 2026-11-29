"""Try smaller versions of the CLIP text encoder and measure how close they stay to FP32.

Run on your own machine (CPU is fine):

    pip install onnx onnx_ir psutil
    python scripts/shrink_text_encoder.py data/visgen_index

It writes candidates to <index>/text_encoder/candidates/ and prints a table. A candidate is
safe when min cosine >= 0.99 and top-10 overlap >= 0.9. Copy the smallest safe one over
text_encoder.onnx (keep a backup of the FP32 file).
"""

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np


def variants():
    # name, bits, op types. Weight-only quantization keeps activations in FP32, which is
    # what CLIP needs (dynamic INT8 on activations dropped cosine to ~0.89).
    # 8-bit Gather is not supported, so the 100 MB word-embedding table needs 4-bit.
    return [
        ("w8", [(8, ("MatMul",))]),
        ("w8_w4emb", [(4, ("Gather",)), (8, ("MatMul",))]),  # 4-bit lookup table, 8-bit layers
        ("w4", [(4, ("MatMul", "Gather"))]),
    ]


def build_variant(fp32_path, out_path, steps):
    import onnx

    model = onnx.load(str(fp32_path))
    for bits, op_types in steps:
        model = quantize_step(model, bits, op_types)
    onnx.save(model, str(out_path))


def quantize_step(model, bits, op_types):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    if "Gather" in op_types:
        # Quantized Gather needs a newer opset; convert properly first so ops like
        # ReduceL2 move their "axes" attribute to an input instead of breaking.
        from onnx import version_converter

        model = version_converter.convert_version(model, 21)
    kwargs = dict(bits=bits, block_size=32, is_symmetric=True, op_types_to_quantize=op_types)
    if "Gather" in op_types:
        kwargs["quant_axes"] = (("Gather", 1), ("MatMul", 0))
    quant = MatMulNBitsQuantizer(model, **kwargs)
    quant.process()
    return quant.model.model


def load_session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def encode_all(sess, token_lists):
    out = []
    for ids in token_lists:
        v = sess.run(None, {"input_ids": np.asarray([ids], dtype=np.int64)})[0][0]
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


def peak_rss_mb(path, sample_ids):
    """Memory used by loading the model and running one query, in a fresh process."""
    import subprocess

    code = (
        "import numpy as np, onnxruntime as ort, psutil, os;"
        "o=ort.SessionOptions(); o.intra_op_num_threads=1;"
        f"s=ort.InferenceSession(r'{path}', o, providers=['CPUExecutionProvider']);"
        f"s.run(None, {{'input_ids': np.asarray([{list(sample_ids)}], dtype=np.int64)}});"
        "print(psutil.Process(os.getpid()).memory_info().rss // 2**20)"
    )
    try:
        return int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_dir", type=Path)
    ap.add_argument("--prompts", type=int, default=200, help="how many dataset prompts to compare on")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    enc_dir = args.index_dir / "text_encoder"
    fp32 = enc_dir / "text_encoder.onnx"
    tok = Tokenizer.from_file(str(enc_dir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(77)

    # Queries: real prompts (truncated like users type them) plus a few short ones.
    prompts = ["a cat", "castle at sunset", "cyberpunk city", "portrait of an old man", "ramen"]
    meta = args.index_dir / "metadata.parquet"
    if meta.exists():
        import pandas as pd

        sample = pd.read_parquet(meta, columns=["prompt"]).prompt.sample(args.prompts, random_state=0)
        prompts += [" ".join(p.split()[:12]) for p in sample]
    token_lists = [tok.encode(p.lower()).ids for p in prompts]

    emb_path = args.index_dir / "embeddings.npy"
    images = np.load(emb_path).astype(np.float32) if emb_path.exists() else None

    ref = encode_all(load_session(fp32), token_lists)
    ref_top = np.argsort(-(images @ ref.T), axis=0)[:10].T if images is not None else None

    cand_dir = enc_dir / "candidates"
    cand_dir.mkdir(exist_ok=True)
    rows = [("fp32 (current)", fp32)]
    for name, steps in variants():
        out = cand_dir / f"text_encoder_{name}.onnx"
        try:
            t = time.time()
            build_variant(fp32, out, steps)
            print(f"built {name} in {time.time() - t:.0f}s")
            rows.append((name, out))
        except Exception as exc:  # not every onnxruntime version supports every option
            print(f"skipped {name}: {type(exc).__name__}: {str(exc)[:150]}")

    print(f"\ncompared on {len(prompts)} queries\n")
    print(f"{'variant':<20}{'size MB':>9}{'RAM MB':>8}{'ms/query':>10}{'min cos':>9}{'mean cos':>10}{'top10 overlap':>15}")
    for name, path in rows:
        try:
            sess = load_session(path)
        except Exception as exc:
            print(f"{name:<20} could not load: {str(exc)[:120]}")
            continue
        t = time.perf_counter()
        got = encode_all(sess, token_lists)
        ms = (time.perf_counter() - t) * 1000 / len(token_lists)
        cos = np.sum(got * ref, axis=1)
        if ref_top is not None:
            top = np.argsort(-(images @ got.T), axis=0)[:10].T
            overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top, ref_top)])
            overlap_s = f"{overlap:.3f}"
        else:
            overlap_s = "n/a"
        rss = peak_rss_mb(path, token_lists[0])
        print(f"{name:<20}{os.path.getsize(path) / 2**20:>9.1f}{rss or 0:>8}{ms:>10.1f}"
              f"{cos.min():>9.4f}{cos.mean():>10.4f}{overlap_s:>15}")
        del sess
        gc.collect()

    print("\nSafe = min cos >= 0.99 and top10 overlap >= 0.9. Pick the smallest safe one.")


if __name__ == "__main__":
    main()
