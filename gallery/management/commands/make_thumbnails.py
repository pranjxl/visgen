from django.core.management.base import BaseCommand

from gallery.models import GeneratedImage
from gallery.thumbs import attach_thumbnail


class Command(BaseCommand):
    help = "Create 512px WebP thumbnails for generated images that don't have one."

    def handle(self, *args, **opts):
        n = 0
        for img in GeneratedImage.objects.filter(source="generated", thumb="").exclude(image=""):
            with img.image.open("rb") as fh:
                attach_thumbnail(img, fh.read())
            img.save(update_fields=["thumb", "width", "height"])
            n += 1
        self.stdout.write(self.style.SUCCESS(f"Made {n} thumbnails."))
