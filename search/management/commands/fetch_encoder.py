import json
import shutil
import tempfile
from pathlib import Path

import requests
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from search.management.commands.upload_encoder import FILES, sha256


class Command(BaseCommand):
    help = "Download the text encoder from TEXT_ENCODER_URL (used by the Render build). Skips files that match."

    def handle(self, *args, **opts):
        base = settings.TEXT_ENCODER_URL
        dest = Path(settings.VISGEN_INDEX_DIR) / "text_encoder"
        if not base:
            if all((dest / f).exists() for f in FILES):
                self.stdout.write("TEXT_ENCODER_URL not set; using the encoder already in place.")
                return
            raise CommandError("TEXT_ENCODER_URL is not set and no local encoder exists.")

        manifest = requests.get(f"{base}/manifest.json", timeout=30)
        manifest.raise_for_status()
        files = json.loads(manifest.content)["files"]
        dest.mkdir(parents=True, exist_ok=True)

        for name in FILES:
            expected = files[name]["sha256"]
            target = dest / name
            if target.exists() and sha256(target) == expected:
                self.stdout.write(f"  {name}: up to date")
                continue
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
                with requests.get(f"{base}/{name}", stream=True, timeout=60) as r:
                    r.raise_for_status()
                    for chunk in r.iter_content(1 << 20):
                        tmp.write(chunk)
            if sha256(Path(tmp.name)) != expected:
                Path(tmp.name).unlink()
                raise CommandError(f"{name}: checksum mismatch, download corrupted")
            shutil.move(tmp.name, target)
            self.stdout.write(f"  {name}: downloaded ({target.stat().st_size / 2**20:.1f} MB)")
        self.stdout.write(self.style.SUCCESS("Text encoder ready."))
