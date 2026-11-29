from django.urls import path

from . import views

urlpatterns = [
    path("api/generate", views.api_generate, name="api_generate"),
    path("api/random-prompt", views.random_prompt, name="random_prompt"),
    path("generate/", views.generate_page, name="generate_page"),
]
