from django.core.management.base import BaseCommand

from generate.providers import PROVIDERS
from generate.service import generate_image


class Command(BaseCommand):
    help = 'Test generation, e.g.  python manage.py try_provider "a red fox" --provider cloudflare'

    def add_arguments(self, parser):
        parser.add_argument("prompt")
        parser.add_argument("--provider", choices=list(PROVIDERS), help="test one provider only")

    def handle(self, *args, prompt, provider=None, **opts):
        outcome = generate_image(prompt, only=provider)
        for a in outcome.attempts:
            self.stdout.write(f"  {a['provider']:<13} {a['status']}  {a.get('detail', '')}")
        if outcome.ok:
            self.stdout.write(self.style.SUCCESS(f"Saved image #{outcome.image.id}: {outcome.image.image.path}"))
        else:
            self.stdout.write(self.style.ERROR("All providers failed."))
