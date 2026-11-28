from django.urls import path

from . import views

urlpatterns = [
    path("api/generate", views.api_generate, name="api_generate"),
    path("generate/", views.generate_page, name="generate_page"),
]
