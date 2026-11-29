"""Per-visitor likes and history, kept in the Django session (no accounts needed)."""

MAX_LIKES = 500
MAX_HISTORY = 100


def liked_ids(request) -> list[int]:
    return list(request.session.get("likes", []))


def is_liked(request, image_id: int) -> bool:
    return image_id in request.session.get("likes", [])


def toggle_like(request, image_id: int) -> bool:
    likes = liked_ids(request)
    if image_id in likes:
        likes.remove(image_id)
        liked = False
    else:
        likes.insert(0, image_id)
        liked = True
    request.session["likes"] = likes[:MAX_LIKES]
    return liked


def history_ids(request) -> list[int]:
    return list(request.session.get("history", []))


def add_history(request, image_id: int):
    hist = [i for i in history_ids(request) if i != image_id]
    request.session["history"] = ([image_id] + hist)[:MAX_HISTORY]
