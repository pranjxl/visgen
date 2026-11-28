from django.contrib import admin
from django.urls import path

from gallery import views as gallery_views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("health/", gallery_views.health, name="health"),
    path("", gallery_views.home, name="home"),
]
