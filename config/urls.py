from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

from gallery import views as gallery_views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("health/", gallery_views.health, name="health"),
    # Browsers and crawlers ask for /favicon.ico at the root no matter what the HTML says.
    path("favicon.ico", gallery_views.favicon),
    path("", include("generate.urls")),
    path("", include("search.urls")),
    path("", include("gallery.urls")),
]

if settings.DEBUG and not settings.USE_HF:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
