"""Phase 5: embedding new images. Uses a tiny random CLIP so no download is needed."""

import io
import shutil
import tempfile
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.test import TestCase, override_settings
from PIL import Image

from gallery.models import GeneratedImage
from gallery.thumbs import attach_thumbnail
from search import dispatch, embedder
from search.models import ImageEmbedding

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # the web server does not install torch
    HAVE_TORCH = False


def save_tiny_clip(path: Path):
    import torch
    from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel

    torch.manual_seed(0)
    cfg = CLIPConfig(
        text_config=dict(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, max_position_embeddings=77),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                           image_size=224, patch_size=32),
        projection_dim=512,
    )
    CLIPModel(cfg).save_pretrained(path)
    CLIPImageProcessor().save_pretrained(path)  # defaults are CLIP's resize/crop/normalise


def jpeg(color, size=(640, 480)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def make_generated(prompt, color):
    img = GeneratedImage(prompt=prompt, provider="cloudflare")
    data = jpeg(color)
    img.image.save(f"{prompt[:10]}.jpg", ContentFile(data), save=False)
    attach_thumbnail(img, data)
    img.save()
    return img


if HAVE_TORCH:
    class EmbedPendingTests(TestCase):
        @classmethod
        def setUpClass(cls):
            super().setUpClass()
            cls.tmp = Path(tempfile.mkdtemp())
            save_tiny_clip(cls.tmp / "clip")
            cls.override = override_settings(CLIP_MODEL_NAME=str(cls.tmp / "clip"), MEDIA_ROOT=cls.tmp / "media")
            cls.override.enable()
            embedder.get_image_embedder.cache_clear()

        @classmethod
        def tearDownClass(cls):
            cls.override.disable()
            embedder.get_image_embedder.cache_clear()
            shutil.rmtree(cls.tmp, ignore_errors=True)
            super().tearDownClass()

        def test_embeds_new_images_and_is_idempotent(self):
            a = make_generated("a red square", "red")
            b = make_generated("a blue square", "blue")
            out = StringIO()
            call_command("embed_pending", stdout=out)
            self.assertIn("Embedded 2", out.getvalue())
            v = np.asarray(ImageEmbedding.objects.get(image=a).vector)
            self.assertEqual(v.shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=4)

            out = StringIO()
            call_command("embed_pending", stdout=out)
            self.assertIn("Nothing to embed", out.getvalue())

            # Now the image shows up in "similar" for the other one.
            r = self.client.get(f"/api/images/{a.id}/similar").json()
            self.assertEqual([x["id"] for x in r["results"]], [b.id])

        def test_broken_file_is_marked_and_skipped(self):
            img = make_generated("broken", "green")
            img.thumb.delete(save=False)
            img.image.save("broken.jpg", ContentFile(b"not an image"), save=False)
            img.thumb = ""
            img.save()
            call_command("embed_pending", stdout=StringIO(), stderr=StringIO())
            img.refresh_from_db()
            self.assertTrue(img.embed_error.startswith("open:"))
            self.assertFalse(ImageEmbedding.objects.filter(image=img).exists())

            out = StringIO()
            call_command("embed_pending", stdout=out, stderr=StringIO())
            self.assertIn("Nothing to embed", out.getvalue())  # not retried by default

            img.image.save("fixed.jpg", ContentFile(jpeg("green")), save=False)
            img.save()
            out = StringIO()
            call_command("embed_pending", "--retry-failed", stdout=out, stderr=StringIO())
            self.assertIn("Embedded 1", out.getvalue())
            img.refresh_from_db()
            self.assertEqual(img.embed_error, "")

        def test_check_embedder_matches_itself(self):
            img = make_generated("dataset-like", "purple")
            GeneratedImage.objects.filter(pk=img.pk).update(source="dataset")
            vec = embedder.get_image_embedder().embed([embedder.open_for_embedding(img)])[0]
            ImageEmbedding.objects.create(image=img, vector=vec)
            out = StringIO()
            call_command("check_embedder", "-n", "5", stdout=out)
            self.assertIn("matches the Kaggle embeddings", out.getvalue())

        def test_thumbnail_is_used_for_embedding(self):
            img = make_generated("thumb check", "orange")
            self.assertEqual(embedder.open_for_embedding(img).size, (512, 384))


class DispatchTests(TestCase):
    def setUp(self):
        dispatch._last["t"] = 0.0

    def test_no_config_does_nothing(self):
        with mock.patch("search.dispatch.requests.post") as post:
            self.assertFalse(dispatch.request_embedding(background=False))
        post.assert_not_called()

    @override_settings(GITHUB_DISPATCH_REPO="pranjxl/visgen", GITHUB_DISPATCH_TOKEN="tok")
    def test_dispatch_and_debounce(self):
        with mock.patch("search.dispatch.requests.post", return_value=mock.Mock(status_code=204)) as post:
            self.assertTrue(dispatch.request_embedding(background=False))
            self.assertFalse(dispatch.request_embedding(background=False))  # within 60 s
        post.assert_called_once()
        url = post.call_args[0][0]
        self.assertEqual(url, "https://api.github.com/repos/pranjxl/visgen/dispatches")
        self.assertEqual(post.call_args[1]["json"], {"event_type": "embed-images"})

    @override_settings(GITHUB_DISPATCH_REPO="pranjxl/visgen", GITHUB_DISPATCH_TOKEN="tok")
    def test_dispatch_errors_never_raise(self):
        import requests

        with mock.patch("search.dispatch.requests.post", side_effect=requests.ConnectionError("down")):
            self.assertTrue(dispatch.request_embedding(background=False))
