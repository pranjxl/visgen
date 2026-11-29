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
from search import services
from search.backends import nearest
from search.models import ImageEmbedding

VOCAB = ["[UNK]", "castle", "hill", "cat", "cute", "ramen", "bowl", "a", "on"]
DIM = 512  # real CLIP size; words use the first len(VOCAB) dimensions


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
    table = np.eye(len(VOCAB), DIM, dtype=np.float32)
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
        services._query_vector.cache_clear()

    def load(self):
        call_command("import_dataset", stdout=StringIO())
        call_command("load_embeddings", stdout=StringIO())
        return {img.index_row: img.id for img in GeneratedImage.objects.all()}

    def test_encoder_is_normalised(self):
        v = encoder_mod.get_encoder().encode("A Cute CAT")
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

    def test_import_and_load_are_idempotent(self):
        self.load()
        self.load()
        self.assertEqual(GeneratedImage.objects.filter(source="dataset").count(), 3)
        self.assertEqual(ImageEmbedding.objects.count(), 3)
        self.assertTrue((self.tmp / "media" / "dataset" / "img0.webp").exists())

    def test_search_ranks_right_image_first(self):
        ids = self.load()
        self.assertEqual(nearest(services.query_vector("cute cat"), 3)[0][0], ids[1])
        self.assertEqual(nearest(services.query_vector("ramen bowl"), 3)[0][0], ids[2])

    def test_search_api(self):
        ids = self.load()
        r = self.client.get("/api/search", {"q": "castle on a hill"}).json()
        self.assertEqual(r["results"][0]["id"], ids[0])
        self.assertEqual(r["results"][0]["prompt"], "a castle on a hill")
        self.assertGreater(r["results"][0]["score"], r["results"][-1]["score"])
        self.assertFalse(r["has_more"])

        r = self.client.get("/api/search").json()  # empty query lists newest images
        self.assertEqual(len(r["results"]), 3)

    def test_similar_api_excludes_itself(self):
        ids = self.load()
        r = self.client.get(f"/api/images/{ids[1]}/similar").json()
        self.assertNotIn(ids[1], [x["id"] for x in r["results"]])
        self.assertEqual(len(r["results"]), 2)
        self.assertEqual(self.client.get("/api/images/999999/similar").status_code, 404)

    def test_image_detail_api(self):
        ids = self.load()
        r = self.client.get(f"/api/images/{ids[2]}").json()
        self.assertEqual(r["prompt"], "a bowl of ramen")
        self.assertEqual(r["source"], "dataset")

    def test_search_command(self):
        self.load()
        out = StringIO()
        call_command("search_index", "castle on a hill", "-k", "1", stdout=out)
        self.assertIn("a castle on a hill", out.getvalue())
