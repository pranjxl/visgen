"""End-to-end test of the Phase 2 path with a tiny fake index (no Kaggle, no PyTorch)."""

import shutil
import tempfile
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from django.core.management import call_command
from django.test import TestCase, override_settings

from gallery.models import GeneratedImage
from search import encoder as encoder_mod
from search import index as index_mod

VOCAB = ["[UNK]", "castle", "hill", "cat", "cute", "ramen", "bowl", "a", "on"]
DIM = len(VOCAB)


def build_fake_index(root: Path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from PIL import Image
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    enc = root / "text_encoder"
    enc.mkdir(parents=True)
    # Tokenizer: one id per word.
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(enc / "tokenizer.json"))
    # "Encoder": one-hot embedding per token, averaged. Enough to make search deterministic.
    table = np.eye(DIM, dtype=np.float32)
    table[0] = 0
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "input_ids"], ["g"], axis=0),
         helper.make_node("ReduceMean", ["g", "axes"], ["text_embeds"], keepdims=0)],
        "fake_clip_text",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"])],
        [helper.make_tensor_value_info("text_embeds", TensorProto.FLOAT, ["batch", DIM])],
        [numpy_helper.from_array(table, "table"), numpy_helper.from_array(np.array([1], np.int64), "axes")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9  # readable by any recent onnxruntime
    onnx.save(model, enc / "text_encoder.onnx")

    prompts = ["a castle on a hill", "a cute cat", "a bowl of ramen"]
    words = [["castle", "hill"], ["cute", "cat"], ["ramen", "bowl"]]
    emb = np.zeros((3, DIM), np.float32)
    for i, ws in enumerate(words):
        for w in ws:
            emb[i, VOCAB.index(w)] = 1
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.save(root / "embeddings.npy", emb.astype(np.float16))

    (root / "images").mkdir()
    rows = []
    for i, p in enumerate(prompts):
        Image.new("RGB", (64, 64), (i * 80, 100, 150)).save(root / "images" / f"img{i}.webp", "WEBP")
        rows.append(dict(image_name=f"img{i}.png", prompt=p, seed=i, step=50, cfg=7.0, sampler="k_lms",
                         width=512, height=512, file=f"images/img{i}.webp", thumb_w=64, thumb_h=64))
    pd.DataFrame(rows).to_parquet(root / "metadata.parquet", index=False)


class Phase2PipelineTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmp = Path(tempfile.mkdtemp())
        build_fake_index(cls.tmp / "index")
        cls.override = override_settings(VISGEN_INDEX_DIR=cls.tmp / "index", MEDIA_ROOT=cls.tmp / "media")
        cls.override.enable()

    @classmethod
    def tearDownClass(cls):
        cls.override.disable()
        shutil.rmtree(cls.tmp, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        encoder_mod.get_encoder.cache_clear()
        index_mod.load_embeddings.cache_clear()

    def test_encoder_is_normalised(self):
        v = encoder_mod.get_encoder().encode("A Cute CAT")
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

    def test_search_ranks_right_image_first(self):
        vec = encoder_mod.get_encoder().encode("cute cat")
        self.assertEqual(index_mod.top_k(vec, 3)[0][0], 1)
        vec = encoder_mod.get_encoder().encode("ramen bowl")
        self.assertEqual(index_mod.top_k(vec, 3)[0][0], 2)

    def test_import_then_search_command(self):
        out = StringIO()
        call_command("import_dataset", stdout=out)
        self.assertIn("Imported 3", out.getvalue())
        self.assertEqual(GeneratedImage.objects.filter(source="dataset").count(), 3)
        self.assertTrue((self.tmp / "media" / "dataset" / "img0.webp").exists())

        call_command("import_dataset", stdout=out)  # second run adds nothing
        self.assertEqual(GeneratedImage.objects.count(), 3)

        out = StringIO()
        call_command("search_index", "castle on a hill", "-k", "1", stdout=out)
        self.assertIn("a castle on a hill", out.getvalue())
