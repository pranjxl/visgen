"""CLIP text encoder for search queries: ONNX int8 + tokenizers, no PyTorch.

Small enough for a 512 MB free host. Files come from the Phase 2 Kaggle build:
    <VISGEN_INDEX_DIR>/text_encoder/text_encoder.onnx
    <VISGEN_INDEX_DIR>/text_encoder/tokenizer.json
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from django.conf import settings

MAX_TOKENS = 77


class TextEncoder:
    def __init__(self, encoder_dir: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        encoder_dir = Path(encoder_dir)
        self.tokenizer = Tokenizer.from_file(str(encoder_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_TOKENS)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # free hosts have a fraction of a CPU
        self.session = ort.InferenceSession(
            str(encoder_dir / "text_encoder.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, text: str) -> np.ndarray:
        ids = self.tokenizer.encode(text.strip().lower()).ids
        vec = self.session.run(None, {"input_ids": np.asarray([ids], dtype=np.int64)})[0][0]
        norm = np.linalg.norm(vec)
        return (vec / norm if norm > 1e-12 else vec).astype(np.float32)


class EncoderUnavailable(RuntimeError):
    """The text encoder files are missing or could not be loaded."""


@lru_cache(maxsize=1)
def get_encoder() -> TextEncoder:
    enc_dir = Path(settings.VISGEN_INDEX_DIR) / "text_encoder"
    missing = [f for f in ("text_encoder.onnx", "tokenizer.json") if not (enc_dir / f).exists()]
    if missing:
        raise EncoderUnavailable(f"missing {', '.join(missing)} in {enc_dir} (run fetch_encoder)")
    try:
        return TextEncoder(enc_dir)
    except Exception as exc:  # onnxruntime / tokenizers raise assorted exception types
        raise EncoderUnavailable(f"could not load the text encoder: {exc}") from exc
