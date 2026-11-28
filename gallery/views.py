from django.http import JsonResponse
from django.shortcuts import render


def home(request):
    return render(request, "gallery/home.html")


def health(request):
    """Used by the uptime monitor in Phase 6 to keep the free host awake."""
    return JsonResponse({"status": "ok"})
