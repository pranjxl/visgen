import base64
import shutil
import tempfile
from unittest import mock

from django.test import TestCase, override_settings

from gallery.models import GeneratedImage

from .models import DailyUsage
from .providers import GenerationResult, ProviderError, QuotaExhausted
from .service import generate_image

TMP_MEDIA = tempfile.mkdtemp()
FAKE = GenerationResult(image_bytes=b"\xff\xd8fakejpeg", provider="x", model_name="m", seed=1)


def fake_result(name):
    return GenerationResult(image_bytes=b"\xff\xd8fake", provider=name, model_name="m", seed=1)


@override_settings(
    MEDIA_ROOT=TMP_MEDIA,
    CLOUDFLARE_ACCOUNT_ID="acc",
    CLOUDFLARE_API_TOKEN="tok",
    PROVIDER_DAILY_CAPS={"cloudflare": 2, "pollinations": 5, "horde": 5},
)
class ChainTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP_MEDIA, ignore_errors=True)
        super().tearDownClass()

    def patch(self, name, **kw):
        p = mock.patch(f"generate.providers.{name}.{name.capitalize()}Provider.generate", **kw)
        m = p.start()
        self.addCleanup(p.stop)
        return m

    def test_cloudflare_first(self):
        cf = self.patch("cloudflare", return_value=fake_result("cloudflare"))
        po = self.patch("pollinations")
        out = generate_image("a red fox")
        self.assertTrue(out.ok)
        self.assertEqual(out.image.provider, "cloudflare")
        cf.assert_called_once()
        po.assert_not_called()
        self.assertEqual(GeneratedImage.objects.count(), 1)

    def test_falls_back_on_error(self):
        self.patch("cloudflare", side_effect=ProviderError("boom"))
        self.patch("pollinations", side_effect=ProviderError("boom"))
        self.patch("horde", return_value=fake_result("horde"))
        out = generate_image("a red fox")
        self.assertEqual(out.image.provider, "horde")
        self.assertEqual([a["status"] for a in out.attempts], ["error", "error", "ok"])

    def test_quota_exhausted_skips_rest_of_day(self):
        cf = self.patch("cloudflare", side_effect=QuotaExhausted("no neurons"))
        self.patch("pollinations", return_value=fake_result("pollinations"))
        generate_image("one")
        generate_image("two")
        self.assertEqual(cf.call_count, 1)  # second call skipped Cloudflare
        self.assertTrue(DailyUsage.objects.get(provider="cloudflare").exhausted)

    def test_daily_cap(self):
        cf = self.patch("cloudflare", return_value=fake_result("cloudflare"))
        self.patch("pollinations", return_value=fake_result("pollinations"))
        providers = [generate_image(f"p{i}").image.provider for i in range(3)]
        self.assertEqual(providers, ["cloudflare", "cloudflare", "pollinations"])
        self.assertEqual(cf.call_count, 2)

    @override_settings(CLOUDFLARE_API_TOKEN="")
    def test_unconfigured_cloudflare_skipped(self):
        self.patch("pollinations", return_value=fake_result("pollinations"))
        out = generate_image("x")
        self.assertEqual(out.attempts[0]["status"], "not_configured")

    def test_api_success_and_failure(self):
        self.patch("cloudflare", return_value=fake_result("cloudflare"))
        r = self.client.post("/api/generate", {"prompt": "a fox"}, content_type="application/json")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["image"]["provider"], "cloudflare")

        for name in ("cloudflare", "pollinations", "horde"):
            self.patch(name, side_effect=ProviderError("down"))
        r = self.client.post("/api/generate", {"prompt": "a fox"}, content_type="application/json")
        self.assertEqual(r.status_code, 503)
        self.assertEqual(len(r.json()["samples"]), 1)  # the image saved above

    def test_api_validation(self):
        self.assertEqual(self.client.post("/api/generate", {"prompt": ""}, content_type="application/json").status_code, 400)
        self.assertEqual(self.client.post("/api/generate", {"prompt": "x" * 1001}, content_type="application/json").status_code, 400)
        self.assertEqual(self.client.get("/api/generate").status_code, 405)


class CloudflareParsingTests(TestCase):
    @override_settings(CLOUDFLARE_ACCOUNT_ID="acc", CLOUDFLARE_API_TOKEN="tok")
    def test_parses_result_envelope(self):
        from .providers.cloudflare import CloudflareProvider

        resp = mock.Mock(status_code=200, text="{}")
        resp.json.return_value = {"success": True, "result": {"image": base64.b64encode(b"img").decode()}}
        with mock.patch("generate.providers.cloudflare.requests.post", return_value=resp) as post:
            out = CloudflareProvider().generate("fox", 1024, 1024, 7)
        self.assertEqual(out.image_bytes, b"img")
        self.assertIn("/accounts/acc/ai/run/@cf/black-forest-labs/flux-1-schnell", post.call_args[0][0])

    @override_settings(CLOUDFLARE_ACCOUNT_ID="acc", CLOUDFLARE_API_TOKEN="tok")
    def test_429_is_quota(self):
        from .providers.cloudflare import CloudflareProvider

        resp = mock.Mock(status_code=429, text="rate limited")
        with mock.patch("generate.providers.cloudflare.requests.post", return_value=resp):
            with self.assertRaises(QuotaExhausted):
                CloudflareProvider().generate("fox", 1024, 1024, 7)
