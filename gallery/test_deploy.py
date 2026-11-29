"""Phase 6: Hugging Face image storage, upload commands, encoder download, production settings.
The Hugging Face API is faked, so these tests need no network or account."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from io import StringIO
from pathlib import Path
from unittest import mock

from django.conf import settings
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase, TestCase, override_settings

from gallery.hf_storage import HFStorage, repo_path

HF = dict(HF_REPO_ID="pranjxl/visgen-images", HF_TOKEN="hf_test")
BASE = "https://huggingface.co/datasets/pranjxl/visgen-images/resolve/main"


class FakeHub:
    """Just enough of HfApi: an in-memory repo."""

    def __init__(self):
        self.files = {}
        self.commits = 0
        self.fail_next = 0

    def create_repo(self, *a, **kw):
        pass

    def list_repo_files(self, repo_id, repo_type=None, **kw):
        return list(self.files)

    def upload_file(self, *, path_or_fileobj, path_in_repo, **kw):
        data = path_or_fileobj if isinstance(path_or_fileobj, bytes) else Path(path_or_fileobj).read_bytes()
        self.files[path_in_repo] = data
        self.commits += 1

    def create_commit(self, repo_id, operations, **kw):
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("hub hiccup")
        for op in operations:
            self.files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        self.commits += 1

    def delete_file(self, path_in_repo, repo_id, **kw):
        self.files.pop(path_in_repo, None)

    def get(self, url, **kw):
        """Stands in for requests.get on public resolve URLs."""
        key = url.split("/resolve/main/", 1)[1]
        from urllib.parse import unquote

        key = unquote(key)
        body = self.files.get(key)
        resp = mock.MagicMock(status_code=200 if body is not None else 404, content=body or b"")
        resp.iter_content = lambda n: [body or b""]
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda *a: False
        resp.raise_for_status = lambda: None if body is not None else (_ for _ in ()).throw(Exception("404"))
        return resp


class HubTestMixin:
    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.hub = FakeHub()
        for target in ("huggingface_hub.HfApi",):
            p = mock.patch(target, return_value=self.hub)
            p.start()
            self.addCleanup(p.stop)


class RepoPathTests(SimpleTestCase):
    def test_dataset_files_are_sharded_others_untouched(self):
        self.assertEqual(repo_path("dataset/ab12cd.webp"), "dataset/ab/ab12cd.webp")
        self.assertEqual(repo_path("generated/2026/11/x.jpg"), "generated/2026/11/x.jpg")
        self.assertEqual(repo_path("thumbs/2026/11/x.webp"), "thumbs/2026/11/x.webp")

    @override_settings(**HF)
    def test_public_url(self):
        self.assertEqual(HFStorage().url("dataset/ab12cd.webp"), f"{BASE}/dataset/ab/ab12cd.webp")


@override_settings(**HF)
class HFStorageTests(HubTestMixin, SimpleTestCase):
    def test_save_then_open_roundtrip(self):
        s = HFStorage()
        name = s.save("generated/2026/11/abc.jpg", ContentFile(b"\xff\xd8jpeg"))
        self.assertEqual(name, "generated/2026/11/abc.jpg")
        self.assertIn("generated/2026/11/abc.jpg", self.hub.files)
        with mock.patch("gallery.hf_storage.requests.get", side_effect=self.hub.get):
            with s.open(name, "rb") as fh:
                self.assertEqual(fh.read(), b"\xff\xd8jpeg")
            with self.assertRaises(FileNotFoundError):
                s.open("generated/missing.jpg")
        s.delete(name)
        self.assertNotIn(name, self.hub.files)

    @override_settings(HF_TOKEN="")
    def test_save_without_token_fails_clearly(self):
        with self.assertRaisesMessage(RuntimeError, "HF_TOKEN is not set"):
            HFStorage().save("generated/x.jpg", ContentFile(b"x"))


@override_settings(**HF, STORAGES={
    "default": {"BACKEND": "gallery.hf_storage.HFStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
})
class GenerationStorageFailureTests(HubTestMixin, TestCase):
    def test_storage_failure_is_reported_not_crashed(self):
        from generate.providers import GenerationResult
        from generate.service import generate_image

        self.hub.upload_file = mock.Mock(side_effect=ConnectionError("hub down"))
        fake = GenerationResult(image_bytes=b"\xff\xd8x", provider="cloudflare", model_name="m")
        with override_settings(CLOUDFLARE_ACCOUNT_ID="a", CLOUDFLARE_API_TOKEN="t"), \
                mock.patch("generate.providers.cloudflare.CloudflareProvider.generate", return_value=fake):
            out = generate_image("a fox", only="cloudflare")
        self.assertFalse(out.ok)
        self.assertEqual(out.attempts[-1]["status"], "storage_error")

    def test_successful_generation_uploads_image_and_thumbnail(self):
        import io

        from PIL import Image

        from generate.providers import GenerationResult
        from generate.service import generate_image

        buf = io.BytesIO()
        Image.new("RGB", (1024, 1024), "teal").save(buf, "JPEG")
        fake = GenerationResult(image_bytes=buf.getvalue(), provider="cloudflare", model_name="m")
        with override_settings(CLOUDFLARE_ACCOUNT_ID="a", CLOUDFLARE_API_TOKEN="t"), \
                mock.patch("generate.providers.cloudflare.CloudflareProvider.generate", return_value=fake):
            out = generate_image("a teal square", only="cloudflare")
        self.assertTrue(out.ok)
        self.assertTrue(out.image.url.startswith(f"{BASE}/generated/"))
        self.assertTrue(out.image.thumb_url.startswith(f"{BASE}/thumbs/"))
        self.assertEqual(sorted(p.split("/")[0] for p in self.hub.files), ["generated", "thumbs"])


@override_settings(**HF)
class UploadCommandTests(HubTestMixin, SimpleTestCase):
    def make_media(self):
        media = self.tmp / "media"
        (media / "dataset").mkdir(parents=True)
        (media / "generated" / "2026" / "11").mkdir(parents=True)
        for i in range(7):
            (media / "dataset" / f"{i:02d}aa.webp").write_bytes(f"img{i}".encode())
        (media / "generated" / "2026" / "11" / "a.jpg").write_bytes(b"\xff\xd8jpeg")
        return media

    def test_upload_media_batches_shards_and_resumes(self):
        media = self.make_media()
        with override_settings(MEDIA_ROOT=media):
            out = StringIO()
            call_command("upload_media", "--per-commit", "3", stdout=out)
            self.assertIn("uploading 8 in 3 commits", out.getvalue())
            self.assertEqual(self.hub.commits, 3)
            self.assertIn("dataset/00/00aa.webp", self.hub.files)
            self.assertIn("generated/2026/11/a.jpg", self.hub.files)

            (media / "dataset" / "99zz.webp").write_bytes(b"new")
            out = StringIO()
            call_command("upload_media", stdout=out)
            self.assertIn("8 already on Hugging Face, uploading 1", out.getvalue())

    def test_upload_media_retries_a_failed_commit(self):
        media = self.make_media()
        self.hub.fail_next = 1
        with override_settings(MEDIA_ROOT=media), mock.patch("gallery.management.commands.upload_media.time.sleep"):
            err = StringIO()
            call_command("upload_media", stdout=StringIO(), stderr=err)
        self.assertIn("retrying", err.getvalue())
        self.assertEqual(len(self.hub.files), 8)

    @override_settings(HF_TOKEN="")
    def test_upload_media_needs_token(self):
        with self.assertRaisesMessage(CommandError, "HF_TOKEN"):
            call_command("upload_media")

    def test_encoder_upload_then_fetch_with_checksums(self):
        index = self.tmp / "index"
        (index / "text_encoder").mkdir(parents=True)
        (index / "text_encoder" / "tokenizer.json").write_text('{"tok": 1}')
        model = self.tmp / "text_encoder_w8.onnx"
        model.write_bytes(os.urandom(4096))

        with override_settings(VISGEN_INDEX_DIR=index):
            out = StringIO()
            call_command("upload_encoder", str(model), stdout=out)
        url = f"{BASE}/models/clip-vit-b32-text-w8"
        self.assertIn(f"TEXT_ENCODER_URL={url}", out.getvalue())
        manifest = json.loads(self.hub.files["models/clip-vit-b32-text-w8/manifest.json"])
        self.assertEqual(set(manifest["files"]), {"text_encoder.onnx", "tokenizer.json"})

        server = self.tmp / "server_index"
        with override_settings(VISGEN_INDEX_DIR=server, TEXT_ENCODER_URL=url), \
                mock.patch("search.management.commands.fetch_encoder.requests.get", side_effect=self.hub.get):
            out = StringIO()
            call_command("fetch_encoder", stdout=out)
            self.assertIn("text_encoder.onnx: downloaded", out.getvalue())
            self.assertEqual((server / "text_encoder" / "text_encoder.onnx").read_bytes(), model.read_bytes())

            out = StringIO()
            call_command("fetch_encoder", stdout=out)  # rebuild with cache: nothing re-downloaded
            self.assertIn("text_encoder.onnx: up to date", out.getvalue())

            (server / "text_encoder" / "text_encoder.onnx").write_bytes(b"stale")
            self.hub.files["models/clip-vit-b32-text-w8/text_encoder.onnx"] = b"corrupted"
            with self.assertRaises(CommandError):
                call_command("fetch_encoder", stdout=StringIO())
            self.assertEqual((server / "text_encoder" / "text_encoder.onnx").read_bytes(), b"stale")
            self.assertEqual([p.name for p in (server / "text_encoder").iterdir() if p.name.startswith("tmp")], [])


class ProductionSettingsTests(SimpleTestCase):
    """Settings are read at import time, so check them in a fresh interpreter."""

    def run_settings(self, env, code):
        full_env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "DJANGO_", "DATABASE_URL"))}
        full_env.update(env, DJANGO_SETTINGS_MODULE="config.settings")
        return subprocess.run(
            [sys.executable, "-c", "import django; django.setup(); from django.conf import settings as s; " + code],
            cwd=settings.BASE_DIR, env=full_env, capture_output=True, text=True,
        )

    def test_production_requires_secret_key(self):
        r = self.run_settings({"DJANGO_DEBUG": "0"}, "print('started')")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("DJANGO_SECRET_KEY must be set", r.stderr)

    def test_production_with_hugging_face(self):
        env = {"DJANGO_DEBUG": "0", "DJANGO_SECRET_KEY": "x" * 60, "RENDER_EXTERNAL_HOSTNAME": "visgen.onrender.com",
               "HF_REPO_ID": "pranjxl/visgen-images", "HF_TOKEN": "hf_x"}
        code = ("import sys; from django.core.files.storage import default_storage as d; "
                "print(s.STORAGES['default']['BACKEND']); print(d.url('dataset/ab12.webp')); "
                "print('visgen.onrender.com' in s.ALLOWED_HOSTS, s.CSRF_TRUSTED_ORIGINS, s.SECURE_SSL_REDIRECT); "
                "print('huggingface_hub' in sys.modules)")
        r = self.run_settings(env, code)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.strip().splitlines()
        self.assertEqual(lines[0], "gallery.hf_storage.HFStorage")
        self.assertEqual(lines[1], f"{BASE}/dataset/ab/ab12.webp")
        self.assertIn("True ['https://visgen.onrender.com'] True", lines[2])
        self.assertEqual(lines[3], "False")  # building URLs never imports huggingface_hub

    def test_local_dev_uses_filesystem(self):
        r = self.run_settings({}, "print(s.STORAGES['default']['BACKEND'], s.MEDIA_URL)")
        self.assertEqual(r.stdout.strip(), "django.core.files.storage.FileSystemStorage /media/")
