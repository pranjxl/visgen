import hashlib
import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from gallery.hf import api_and_repo
from gallery.hf_storage import public_base

FILES = ("text_encoder.onnx", "tokenizer.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Command(BaseCommand):
    help = "Upload the chosen text encoder + tokenizer to Hugging Face so the server can download it at build time."

    def add_arguments(self, parser):
        parser.add_argument("encoder_file", type=Path,
                            help="e.g. data/visgen_index/text_encoder/candidates/text_encoder_w8.onnx")
        parser.add_argument("--name", default="clip-vit-b32-text-w8", help="folder name in the repo")

    def handle(self, *args, encoder_file, name, **opts):
        tokenizer = Path(settings.VISGEN_INDEX_DIR) / "text_encoder" / "tokenizer.json"
        for p in (encoder_file, tokenizer):
            if not p.exists():
                raise CommandError(f"{p} not found")
        size_mb = encoder_file.stat().st_size / 2**20
        if size_mb > 200:
            self.stderr.write(self.style.WARNING(
                f"{encoder_file.name} is {size_mb:.0f} MB. The FP32 model needs ~300-400 MB RAM; use the w8 one."))

        api, repo = api_and_repo()
        prefix = f"models/{name}"
        manifest = {"name": name, "files": {}}
        for local, remote in ((encoder_file, "text_encoder.onnx"), (tokenizer, "tokenizer.json")):
            api.upload_file(path_or_fileobj=str(local), path_in_repo=f"{prefix}/{remote}", repo_id=repo,
                            repo_type="dataset", commit_message=f"Add {prefix}/{remote}")
            manifest["files"][remote] = {"sha256": sha256(local), "bytes": local.stat().st_size}
            self.stdout.write(f"  uploaded {remote} ({local.stat().st_size / 2**20:.1f} MB)")
        api.upload_file(path_or_fileobj=json.dumps(manifest, indent=2).encode(), path_in_repo=f"{prefix}/manifest.json",
                        repo_id=repo, repo_type="dataset", commit_message=f"Add {prefix}/manifest.json")
        self.stdout.write(self.style.SUCCESS(
            f"Done. Set this on Render:\n  TEXT_ENCODER_URL={public_base(repo)}/{prefix}"))
