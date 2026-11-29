from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("partials/results", views.results_partial, name="results_partial"),
    path("image/<int:image_id>/", views.image_detail, name="image_detail"),
    path("partials/similar/<int:image_id>", views.similar_partial, name="similar_partial"),
    path("image/<int:image_id>/like", views.toggle_like, name="toggle_like"),
    path("likes/", views.likes, name="likes"),
    path("history/", views.history, name="history"),
]
