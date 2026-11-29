"""Django storage backend that keeps images in a public Hugging Face dataset repo.

Free, no card, no bandwidth cap. Reads are plain public URLs (no token, no API call).
Writes (new generations) are commits made with HF_TOKEN.

Hugging Face allows fewer than 10k entries per folder, so dataset thumbnails are sharded by the
first two characters of their (UUID) file name:  dataset/ab12...webp -> dataset/ab/ab12...webp
The database keeps the unsharded name; only the repo path changes.
"""

from urllib.parse import quote

import requests
from django.conf import settings
from django.core.files.base import ContentFile
from django.core.files.storage import Storage
from django.utils.deconstruct import deconstructible

HF_BASE = "https://huggingface.co"


def repo_path(name: str) -> str:
    name = name.replace("\\", "/").lstrip("/")
    parts = name.split("/")
    if len(parts) == 2 and parts[0] == "dataset":
        return f"dataset/{parts[1][:2]}/{parts[1]}"
    return name


def public_base(repo_id: str) -> str:
    return f"{HF_BASE}/datasets/{repo_id}/resolve/main"


@deconstructible
class HFStorage(Storage):
    def __init__(self, repo_id=None, token=None):
        self.repo_id = repo_id or settings.HF_REPO_ID
        self.token = token if token is not None else settings.HF_TOKEN

    def _api(self):
        from huggingface_hub import HfApi  # imported only when writing

        if not self.token:
            raise RuntimeError("HF_TOKEN is not set, so images cannot be uploaded to Hugging Face.")
        return HfApi(token=self.token)

    # -- reading ------------------------------------------------------------
    def url(self, name):
        return f"{public_base(self.repo_id)}/{quote(repo_path(name))}"

    def _open(self, name, mode="rb"):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = requests.get(self.url(name), headers=headers, timeout=60)
        if r.status_code == 404:
            raise FileNotFoundError(name)
        r.raise_for_status()
        return ContentFile(r.content, name=name)

    def exists(self, name):
        # File names are random UUIDs, so they never collide; skipping the API call keeps saves fast.
        return False

    # -- writing ------------------------------------------------------------
    def _save(self, name, content):
        content.seek(0)
        self._api().upload_file(
            path_or_fileobj=content.read(),
            path_in_repo=repo_path(name),
            repo_id=self.repo_id,
            repo_type="dataset",
            commit_message=f"Add {name}",
        )
        return name

    def delete(self, name):
        from huggingface_hub.utils import EntryNotFoundError

        try:
            self._api().delete_file(repo_path(name), self.repo_id, repo_type="dataset",
                                    commit_message=f"Delete {name}")
        except EntryNotFoundError:
            pass
