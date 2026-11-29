from django.urls import path

from . import views

urlpatterns = [
    path("api/search", views.api_search, name="api_search"),
    path("api/images/<int:image_id>", views.api_image, name="api_image"),
    path("api/images/<int:image_id>/similar", views.api_similar, name="api_similar"),
]
