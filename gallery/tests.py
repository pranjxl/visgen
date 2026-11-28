from django.test import TestCase


class Phase0Tests(TestCase):
    def test_health(self):
        self.assertEqual(self.client.get("/health/").json(), {"status": "ok"})

    def test_home(self):
        self.assertContains(self.client.get("/"), "PromptLens")
