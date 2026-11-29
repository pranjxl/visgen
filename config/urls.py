from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

from gallery import views as gallery_views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("health/", gallery_views.health, name="health"),
    path("", include("generate.urls")),
    path("", include("search.urls")),
    path("", gallery_views.home, name="home"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
