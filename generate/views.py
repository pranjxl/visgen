import json

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from .service import fallback_samples, generate_image


def _image_json(img):
    return {
        "id": img.id,
        "url": img.url,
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

    outcome = generate_image(prompt)
    if outcome.ok:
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
    """Minimal page for testing Phase 1. Phase 4 replaces it with the real UI."""
    context = {}
    if request.method == "POST":
        prompt = request.POST.get("prompt", "").strip()[: settings.MAX_PROMPT_LENGTH]
        context["prompt"] = prompt
        if prompt:
            outcome = generate_image(prompt)
            context["outcome"] = outcome
            if not outcome.ok:
                context["samples"] = fallback_samples()
    template = "generate/_result.html" if request.headers.get("HX-Request") else "generate/page.html"
    return render(request, template, context)
