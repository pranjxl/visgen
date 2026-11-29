"""Phase 7: rate limits, prompt safety filter, error pages."""

from unittest import mock

from django.core.cache import cache
from django.db import DatabaseError
from django.template.loader import render_to_string
from django.test import RequestFactory, SimpleTestCase, TestCase, override_settings

from gallery.ratelimit import client_ip
from generate.providers import GenerationResult
from generate.safety import check_prompt, normalise

FAKE = GenerationResult(image_bytes=b"\xff\xd8x", provider="cloudflare", model_name="m")
LIMITS = {"generate": [(2, 600, "ip"), (3, 3600, "global")], "search": [(2, 60, "ip")],
          "browse": [(3, 60, "ip")], "api": [(2, 60, "ip")]}


class ClientIpTests(SimpleTestCase):
    def test_trusts_cloudflare_headers_not_forwarded_for(self):
        rf = RequestFactory()
        r = rf.get("/", HTTP_X_FORWARDED_FOR="1.1.1.1", HTTP_TRUE_CLIENT_IP="9.9.9.9", REMOTE_ADDR="10.0.0.1")
        self.assertEqual(client_ip(r), "9.9.9.9")
        r = rf.get("/", HTTP_X_FORWARDED_FOR="1.1.1.1", HTTP_CF_CONNECTING_IP="8.8.8.8", REMOTE_ADDR="10.0.0.1")
        self.assertEqual(client_ip(r), "8.8.8.8")
        r = rf.get("/", HTTP_X_FORWARDED_FOR="1.1.1.1", REMOTE_ADDR="10.0.0.1")
        self.assertEqual(client_ip(r), "10.0.0.1")  # spoofable header ignored


class SafetyFilterTests(SimpleTestCase):
    def test_blocks(self):
        for prompt in ["a nude woman on a beach", "N4KED statue", "n u d e figure", "NSFW art",
                       "a child wearing a bikini", "teen in underwear", "s.e.x.y pose"]:
            with self.subTest(prompt=prompt):
                self.assertFalse(check_prompt(prompt)[0])

    def test_allows_ordinary_prompts(self):
        for prompt in ["a castle on a hill at sunset", "kids playing football in a park",
                       "a baby elephant taking a bath", "woman in a red swimsuit on a beach",
                       "portrait of an old fisherman, oil painting", "Essex countryside", "a sextant on a desk",
                       "8 k resolution, trending on artstation"]:
            with self.subTest(prompt=prompt):
                self.assertTrue(check_prompt(prompt)[0])

    def test_normalise(self):
        self.assertEqual(normalise("Héllo, W0rld!!"), " hello world ")


@override_settings(RATE_LIMITS=LIMITS, CLOUDFLARE_ACCOUNT_ID="a", CLOUDFLARE_API_TOKEN="t")
class GenerateLimitTests(TestCase):
    def setUp(self):
        cache.clear()
        p = mock.patch("generate.providers.cloudflare.CloudflareProvider.generate", return_value=FAKE)
        self.provider = p.start()
        self.addCleanup(p.stop)

    def post_api(self, prompt="a fox", ip="1.2.3.4"):
        return self.client.post("/api/generate", {"prompt": prompt}, content_type="application/json",
                                HTTP_TRUE_CLIENT_IP=ip)

    def test_per_ip_limit_with_retry_after(self):
        self.assertEqual(self.post_api().status_code, 200)
        self.assertEqual(self.post_api().status_code, 200)
        r = self.post_api()
        self.assertEqual(r.status_code, 429)
        self.assertGreater(int(r["Retry-After"]), 0)
        self.assertIn("try again", r.json()["error"])
        self.assertEqual(self.provider.call_count, 2)
        self.assertEqual(self.post_api(ip="5.6.7.8").status_code, 200)  # another visitor is fine

    def test_global_cap_across_ips(self):
        for ip in ("1.1.1.1", "2.2.2.2", "3.3.3.3"):
            self.assertEqual(self.post_api(ip=ip).status_code, 200)
        self.assertEqual(self.post_api(ip="4.4.4.4").status_code, 429)

    def test_blocked_prompt_never_reaches_a_provider(self):
        r = self.post_api("a naked person")
        self.assertEqual(r.status_code, 422)
        self.provider.assert_not_called()

        r = self.client.post("/generate/", {"prompt": "a naked person"}, HTTP_HX_REQUEST="true")
        self.assertContains(r, "be generated here. Please try a different idea.")
        self.provider.assert_not_called()

    def test_htmx_generate_limit_shows_notice(self):
        for _ in range(2):
            self.client.post("/generate/", {"prompt": "a fox"}, HTTP_HX_REQUEST="true")
        r = self.client.post("/generate/", {"prompt": "a fox"}, HTTP_HX_REQUEST="true")
        self.assertEqual(r.status_code, 429)
        self.assertContains(r, "going a bit fast", status_code=429)
        self.assertNotContains(r, "<html", status_code=429)  # a fragment, not a whole page


@override_settings(RATE_LIMITS=LIMITS)
class SearchLimitAndErrorTests(TestCase):
    def setUp(self):
        cache.clear()

    def fake_search(self):
        p = mock.patch("search.services.search", return_value=(1, [], False))
        p.start()
        self.addCleanup(p.stop)

    def test_search_limit_page(self):
        self.fake_search()
        for q in ("a", "b"):
            self.assertEqual(self.client.get("/", {"q": q}).status_code, 200)
        r = self.client.get("/", {"q": "c"})
        self.assertEqual(r.status_code, 429)
        self.assertContains(r, "Too many requests", status_code=429)
        self.assertEqual(self.client.get("/").status_code, 200)  # browsing without a query isn't limited

    def test_api_limit_is_json(self):
        self.fake_search()
        for _ in range(2):
            self.client.get("/api/search", {"q": "x"})
        r = self.client.get("/api/search", {"q": "x"})
        self.assertEqual(r.status_code, 429)
        self.assertIn("retry_after", r.json())

    def test_search_failure_shows_message_not_500(self):
        with mock.patch("search.services.search", side_effect=DatabaseError("server closed the connection")):
            r = self.client.get("/", {"q": "castle"})
            self.assertEqual(r.status_code, 200)
            self.assertContains(r, "Search is waking up")
            r = self.client.get("/partials/results", {"q": "castle", "page": 2})
            self.assertEqual(r.status_code, 503)
            r = self.client.get("/api/search", {"q": "castle"})
            self.assertEqual(r.status_code, 503)

    @override_settings(VISGEN_INDEX_DIR="/nonexistent/index")
    def test_missing_encoder_is_a_message_not_a_crash(self):
        from search.encoder import get_encoder
        from search.services import _query_vector

        get_encoder.cache_clear()
        _query_vector.cache_clear()
        self.addCleanup(get_encoder.cache_clear)
        r = self.client.get("/", {"q": "castle"})
        self.assertContains(r, "Search is waking up")
        self.assertEqual(self.client.get("/api/search", {"q": "castle"}).status_code, 503)


class ErrorPageTests(TestCase):
    def test_custom_404(self):
        r = self.client.get("/image/999999/")
        self.assertEqual(r.status_code, 404)
        self.assertContains(r, "This page doesn't exist", status_code=404)

    def test_500_page_renders_standalone(self):
        html = render_to_string("500.html")
        self.assertIn("Something went wrong", html)
        self.assertIn("/static/css/app.css", html)


class FaviconTests(TestCase):
    def test_pages_link_the_favicon(self):
        html = self.client.get("/").content.decode()
        self.assertIn('rel="icon" href="/static/icons/favicon.svg"', html)
        self.assertIn('rel="apple-touch-icon"', html)
        self.assertIn("icons/favicon.svg", render_to_string("500.html"))

    def test_root_favicon_redirects_to_static_file(self):
        r = self.client.get("/favicon.ico")
        self.assertEqual(r.status_code, 301)
        self.assertEqual(r["Location"], "/static/icons/favicon.ico")
