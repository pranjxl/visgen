from django.conf import settings
from django.http import Http404, JsonResponse
from django.views.decorators.http import require_GET

from gallery.models import GeneratedImage

from . import services


def _page(request):
    try:
        return int(request.GET.get("page", 1))
    except ValueError:
        return 1


def image_json(img, score=None):
    data = {
        "id": img.id,
        "url": img.url,
        "prompt": img.prompt,
        "width": img.width,
        "height": img.height,
        "source": img.source,
        "provider": img.provider,
    }
    if score is not None:
        data["score"] = round(score, 4)
    return data


@require_GET
def api_search(request):
    q = request.GET.get("q", "")[: settings.MAX_PROMPT_LENGTH]
    page, results, has_more = services.search(q, _page(request))
    return JsonResponse({
        "query": q,
        "page": page,
        "has_more": has_more,
        "results": [image_json(img, s) for img, s in results],
    })


@require_GET
def api_image(request, image_id):
    try:
        img = GeneratedImage.objects.get(pk=image_id)
    except GeneratedImage.DoesNotExist:
        raise Http404
    data = image_json(img)
    data.update({"model": img.model_name, "seed": img.seed, "created_at": img.created_at.isoformat()})
    return JsonResponse(data)


@require_GET
def api_similar(request, image_id):
    if not GeneratedImage.objects.filter(pk=image_id).exists():
        raise Http404
    page, results, has_more = services.similar(image_id, _page(request))
    return JsonResponse({
        "image_id": image_id,
        "page": page,
        "has_more": has_more,
        "results": [image_json(img, s) for img, s in results],
    })
