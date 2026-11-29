import json
import logging

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from gallery import session
from gallery.ratelimit import check as rate_check, limited_response, rate_limit
from gallery.models import GeneratedImage

from .safety import BLOCKED_MESSAGE, check_prompt
from .service import fallback_samples, generate_image

log = logging.getLogger(__name__)


def _image_json(img):
    return {
        "id": img.id,
        "url": img.url,
        "thumb_url": img.thumb_url,
        "prompt": img.prompt,
        "provider": img.provider,
        "model": img.model_name,
        "seed": img.seed,
        "width": img.width,
        "height": img.height,
    }


@csrf_exempt  # public JSON API with no login; abuse limits come in Phase 7
@require_POST
def api_generate(request):
    """POST {"prompt": "..."} -> generated image, or 503 with saved samples."""
    if request.content_type == "application/json":
        try:
            prompt = json.loads(request.body or "{}").get("prompt", "")
        except json.JSONDecodeError:
            return JsonResponse({"error": "invalid JSON"}, status=400)
    else:
        prompt = request.POST.get("prompt", "")

    prompt = (prompt or "").strip()
    if not prompt:
        return JsonResponse({"error": "prompt is required"}, status=400)
    if len(prompt) > settings.MAX_PROMPT_LENGTH:
        return JsonResponse({"error": f"prompt longer than {settings.MAX_PROMPT_LENGTH} characters"}, status=400)
    retry_after = rate_check(request, "generate")
    if retry_after is not None:
        return limited_response(request, retry_after, "json")
    allowed, reason = check_prompt(prompt)
    if not allowed:
        log.info("blocked prompt (%s)", reason)
        return JsonResponse({"error": BLOCKED_MESSAGE}, status=422)

    outcome = generate_image(prompt)
    if outcome.ok:
        session.add_history(request, outcome.image.id)
        return JsonResponse({"image": _image_json(outcome.image), "attempts": outcome.attempts})
    return JsonResponse(
        {
            "error": "Live generation is unavailable right now. Here are some saved images.",
            "attempts": outcome.attempts,
            "samples": [_image_json(i) for i in fallback_samples()],
        },
        status=503,
    )


def generate_page(request):
    context = {"prompt": request.GET.get("prompt", "")[: settings.MAX_PROMPT_LENGTH]}
    if request.method == "POST":
        prompt = request.POST.get("prompt", "").strip()[: settings.MAX_PROMPT_LENGTH]
        context["prompt"] = prompt
        if prompt:
            retry_after = rate_check(request, "generate")
            if retry_after is not None:
                return limited_response(request, retry_after)
            allowed, reason = check_prompt(prompt)
            if not allowed:
                log.info("blocked prompt (%s)", reason)
                context["notice"] = BLOCKED_MESSAGE
                return render(request, "generate/_result.html" if request.headers.get("HX-Request")
                              else "generate/page.html", context)
            outcome = generate_image(prompt)
            context["outcome"] = outcome
            if outcome.ok:
                session.add_history(request, outcome.image.id)
            else:
                context["samples"] = fallback_samples()
    template = "generate/_result.html" if request.headers.get("HX-Request") else "generate/page.html"
    return render(request, template, context)


@rate_limit("api", kind="json")
@require_GET
def random_prompt(request):
    """'Surprise me': a random prompt from the dataset."""
    img = GeneratedImage.objects.filter(source="dataset").order_by("?").only("prompt").first()
    return JsonResponse({"prompt": img.prompt if img else "a lighthouse on a cliff at sunset, oil painting"})
