from django.conf import settings
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_POST

from search import services

from . import session
from .models import GeneratedImage


def health(request):
    """Used by the uptime monitor in Phase 6 to keep the free host awake."""
    return JsonResponse({"status": "ok"})


def _page(request):
    try:
        return max(1, int(request.GET.get("page", 1)))
    except ValueError:
        return 1


def _grid_context(results, has_more, next_url):
    return {"images": [img for img, _ in results], "has_more": has_more, "next_url": next_url}


def home(request):
    q = request.GET.get("q", "").strip()[: settings.MAX_PROMPT_LENGTH]
    page, results, has_more = services.search(q, 1)
    ctx = _grid_context(results, has_more, f"/partials/results?{_qs(q, 2)}")
    ctx.update(q=q, total=GeneratedImage.objects.count())
    return render(request, "gallery/home.html", ctx)


def results_partial(request):
    """Next page of search results, appended by infinite scroll."""
    q = request.GET.get("q", "").strip()[: settings.MAX_PROMPT_LENGTH]
    page, results, has_more = services.search(q, _page(request))
    return render(request, "gallery/_grid_page.html",
                  _grid_context(results, has_more, f"/partials/results?{_qs(q, page + 1)}"))


def image_detail(request, image_id):
    img = get_object_or_404(GeneratedImage, pk=image_id)
    page, results, has_more = services.similar(img.id, 1)
    ctx = _grid_context(results, has_more, f"/partials/similar/{img.id}?page=2")
    ctx.update(img=img, liked=session.is_liked(request, img.id))
    return render(request, "gallery/detail.html", ctx)


def similar_partial(request, image_id):
    if not GeneratedImage.objects.filter(pk=image_id).exists():
        raise Http404
    page, results, has_more = services.similar(image_id, _page(request))
    return render(request, "gallery/_grid_page.html",
                  _grid_context(results, has_more, f"/partials/similar/{image_id}?page={page + 1}"))


@require_POST
def toggle_like(request, image_id):
    get_object_or_404(GeneratedImage, pk=image_id)
    liked = session.toggle_like(request, image_id)
    return render(request, "gallery/_like_button.html", {"img_id": image_id, "liked": liked})


def _images_in_order(ids):
    found = GeneratedImage.objects.in_bulk(ids)
    return [found[i] for i in ids if i in found]


def likes(request):
    images = _images_in_order(session.liked_ids(request))
    return render(request, "gallery/collection.html", {
        "title": "Likes", "images": images,
        "empty": "Nothing liked yet. Open any image and press the heart.",
    })


def history(request):
    images = _images_in_order(session.history_ids(request))
    return render(request, "gallery/collection.html", {
        "title": "Your generations", "images": images,
        "empty": "You haven't generated anything in this browser yet.",
    })


def _qs(q, page):
    from urllib.parse import urlencode

    return urlencode({"q": q, "page": page}) if q else f"page={page}"
