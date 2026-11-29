import logging

from django.conf import settings
from django.db import DatabaseError
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_POST

from search import services

from . import session
from .ratelimit import check as rate_check, limited_response, rate_limit
from .models import GeneratedImage

log = logging.getLogger(__name__)
SEARCH_DOWN = "Search is waking up or briefly unavailable. Please try again in a few seconds."


def favicon(request):
    """/favicon.ico -> the static icon. Resolved per request: the static manifest may not exist
    when URLs are first loaded (e.g. in the GitHub Actions embedding job)."""
    from django.http import HttpResponsePermanentRedirect
    from django.templatetags.static import static

    return HttpResponsePermanentRedirect(static("icons/favicon.ico"))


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


def _safe_search(q, page):
    """Search, but turn a sleeping database or encoder problem into a message instead of a 500."""
    try:
        return services.search(q, page), None
    except (DatabaseError, OSError, RuntimeError) as exc:
        log.exception("search failed: %s", exc)
        return (page, [], False), SEARCH_DOWN


def home(request):
    q = request.GET.get("q", "").strip()[: settings.MAX_PROMPT_LENGTH]
    if q:
        retry_after = rate_check(request, "search")
        if retry_after is not None:
            return limited_response(request, retry_after)
    (page, results, has_more), error = _safe_search(q, 1)
    ctx = _grid_context(results, has_more, f"/partials/results?{_qs(q, 2)}")
    try:
        total = GeneratedImage.objects.count()
    except DatabaseError:
        total = 0
    ctx.update(q=q, total=total, error=error)
    return render(request, "gallery/home.html", ctx)


@rate_limit("browse")
def results_partial(request):
    """Next page of search results, appended by infinite scroll."""
    q = request.GET.get("q", "").strip()[: settings.MAX_PROMPT_LENGTH]
    (page, results, has_more), error = _safe_search(q, _page(request))
    if error:
        return render(request, "_notice.html", {"message": error, "tone": "warn"}, status=503)
    return render(request, "gallery/_grid_page.html",
                  _grid_context(results, has_more, f"/partials/results?{_qs(q, page + 1)}"))


@rate_limit("browse")
def image_detail(request, image_id):
    img = get_object_or_404(GeneratedImage, pk=image_id)
    page, results, has_more = services.similar(img.id, 1)
    ctx = _grid_context(results, has_more, f"/partials/similar/{img.id}?page=2")
    ctx.update(img=img, liked=session.is_liked(request, img.id))
    return render(request, "gallery/detail.html", ctx)


@rate_limit("browse")
def similar_partial(request, image_id):
    if not GeneratedImage.objects.filter(pk=image_id).exists():
        raise Http404
    page, results, has_more = services.similar(image_id, _page(request))
    return render(request, "gallery/_grid_page.html",
                  _grid_context(results, has_more, f"/partials/similar/{image_id}?page={page + 1}"))


@rate_limit("browse")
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
