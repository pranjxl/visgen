from django.contrib import admin

from .models import GeneratedImage


@admin.register(GeneratedImage)
class GeneratedImageAdmin(admin.ModelAdmin):
    list_display = ("id", "prompt", "provider", "source", "liked", "created_at")
    list_filter = ("provider", "source", "liked")
    search_fields = ("prompt",)
