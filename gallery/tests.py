import shutil
import tempfile
from io import StringIO
from pathlib import Path

from django.core.management import call_command
from django.test import TestCase, override_settings

from gallery.models import GeneratedImage
from search import encoder as encoder_mod
from search import services
from search.tests import build_fake_index


class Phase0Tests(TestCase):
    def test_health(self):
        self.assertEqual(self.client.get("/health/").json(), {"status": "ok"})

    def test_home_empty_db(self):
        r = self.client.get("/")
        self.assertContains(r, "Describe it.")


class FrontendTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmp = Path(tempfile.mkdtemp())
        build_fake_index(cls.tmp / "index")
        cls.override = override_settings(VISGEN_INDEX_DIR=cls.tmp / "index", MEDIA_ROOT=cls.tmp / "media",
                                         SEARCH_PAGE_SIZE=2)
        cls.override.enable()

    @classmethod
    def tearDownClass(cls):
        cls.override.disable()
        shutil.rmtree(cls.tmp, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        encoder_mod.get_encoder.cache_clear()
        services._query_vector.cache_clear()
        call_command("import_dataset", stdout=StringIO())
        call_command("load_embeddings", stdout=StringIO())
        self.ids = {img.prompt: img.id for img in GeneratedImage.objects.all()}

    def test_search_page_and_infinite_scroll(self):
        r = self.client.get("/", {"q": "cute cat"})
        self.assertContains(r, 'class="card')
        self.assertContains(r, f'/image/{self.ids["a cute cat"]}/')
        self.assertContains(r, 'hx-get="/partials/results?q=cute+cat&amp;page=2"')  # page size 2, 3 images

        r = self.client.get("/partials/results", {"q": "cute cat", "page": 2})
        self.assertEqual(r.content.decode().count('class="card group'), 1)
        self.assertContains(r, 'hx-swap-oob="true"')
        self.assertContains(r, "reached the end.")

    def test_search_no_results_offers_generate(self):
        GeneratedImage.objects.all().delete()
        r = self.client.get("/", {"q": "nothing"})
        self.assertContains(r, "Generate this prompt")

    def test_detail_page(self):
        img_id = self.ids["a bowl of ramen"]
        r = self.client.get(f"/image/{img_id}/")
        self.assertContains(r, "a bowl of ramen")
        self.assertContains(r, "Copy prompt")
        self.assertContains(r, "/generate/?prompt=a%20bowl%20of%20ramen")
        self.assertContains(r, "Similar images")
        self.assertNotContains(r, f'href="/image/{img_id}/" class="card')  # not similar to itself
        self.assertEqual(self.client.get("/image/999999/").status_code, 404)

    def test_likes_are_per_session(self):
        img_id = self.ids["a cute cat"]
        r = self.client.post(f"/image/{img_id}/like")
        self.assertContains(r, "Liked")
        self.assertContains(self.client.get("/likes/"), f"/image/{img_id}/")
        self.assertContains(self.client.get(f"/image/{img_id}/"), "Liked")

        other = self.client_class()
        self.assertContains(other.get("/likes/"), "Nothing liked yet")

        r = self.client.post(f"/image/{img_id}/like")  # toggle off
        self.assertNotContains(r, "Liked")
        self.assertContains(self.client.get("/likes/"), "Nothing liked yet")
        self.assertEqual(self.client.get(f"/image/{img_id}/like").status_code, 405)

    def test_history_page(self):
        self.assertContains(self.client.get("/history/"), "generated anything in this browser")
        session = self.client.session
        session["history"] = [self.ids["a cute cat"]]
        session.save()
        self.assertContains(self.client.get("/history/"), f"/image/{self.ids['a cute cat']}/")

    def test_generate_page_prefill_and_random_prompt(self):
        self.assertContains(self.client.get("/generate/", {"prompt": "a red fox"}), ">a red fox</textarea>")
        self.assertIn(self.client.get("/api/random-prompt").json()["prompt"], self.ids)


class ThumbnailTests(TestCase):
    def test_make_thumbnail(self):
        import io

        from PIL import Image

        from gallery.thumbs import make_thumbnail

        buf = io.BytesIO()
        Image.new("RGB", (1024, 768), "red").save(buf, "JPEG")
        thumb, w, h = make_thumbnail(buf.getvalue())
        self.assertEqual((w, h), (1024, 768))
        self.assertEqual(Image.open(io.BytesIO(thumb.read())).size, (512, 384))
