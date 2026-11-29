import time
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from gallery.hf import api_and_repo
from gallery.hf_storage import repo_path


class Command(BaseCommand):
    help = "Upload everything in MEDIA_ROOT to the Hugging Face dataset repo. Safe to re-run (skips uploaded files)."

    def add_arguments(self, parser):
        parser.add_argument("--per-commit", type=int, default=500, help="files per commit")
        parser.add_argument("--prefix", default="", help="only upload files under this folder, e.g. dataset")

    def handle(self, *args, per_commit, prefix, **opts):
        from huggingface_hub import CommitOperationAdd

        root = Path(settings.MEDIA_ROOT)
        if not (root / prefix).exists():
            raise CommandError(f"{root / prefix} does not exist")
        api, repo = api_and_repo()

        t = time.time()
        remote = set(api.list_repo_files(repo, repo_type="dataset"))
        files = sorted(p for p in (root / prefix).rglob("*") if p.is_file())
        todo = [(p, repo_path(p.relative_to(root).as_posix())) for p in files]
        todo = [(p, rp) for p, rp in todo if rp not in remote]
        self.stdout.write(f"{len(files):,} local files, {len(files) - len(todo):,} already on Hugging Face, "
                          f"uploading {len(todo):,} in {-(-len(todo) // per_commit)} commits "
                          f"(listing took {time.time() - t:.0f}s)")

        t = time.time()
        for n, start in enumerate(range(0, len(todo), per_commit), 1):
            batch = todo[start:start + per_commit]
            ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(p)) for p, rp in batch]
            for attempt in range(1, 4):
                try:
                    api.create_commit(repo, ops, repo_type="dataset", num_threads=8,
                                      commit_message=f"Upload media ({start + len(batch):,}/{len(todo):,})")
                    break
                except Exception as exc:  # network hiccups and 429s: wait and retry
                    if attempt == 3:
                        raise CommandError(f"Commit failed 3 times ({exc}). Re-run the command to resume.")
                    self.stderr.write(f"  commit failed ({exc}); retrying in {30 * attempt}s")
                    time.sleep(30 * attempt)
            done = start + len(batch)
            self.stdout.write(f"  {done:,}/{len(todo):,}  ({done / max(time.time() - t, 1e-6):.0f} files/s)")
        self.stdout.write(self.style.SUCCESS(f"Uploaded {len(todo):,} files in {time.time() - t:.0f}s"))
