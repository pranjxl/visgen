"""Record a short demo of the live site and save it as docs/demo.gif for the README.

    pip install playwright imageio-ffmpeg
    playwright install chromium
    python scripts/record_demo.py --url https://visgen.onrender.com

Open the site once in your browser first so the free server is awake.
"""

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def type_slowly(page, selector, text, delay=70):
    page.click(selector)
    page.fill(selector, "")
    page.type(selector, text, delay=delay)


def record(url: str, out: Path, query: str, generate: bool, width: int, fps: int):
    from playwright.sync_api import sync_playwright

    tmp = Path(tempfile.mkdtemp())
    cut = None
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 800},
            record_video_dir=str(tmp),
            record_video_size={"width": 1280, "height": 800},
        )
        page = ctx.new_page()
        t0 = time.monotonic()

        page.goto(url, wait_until="networkidle")
        page.wait_for_timeout(1200)

        type_slowly(page, "input[name=q]", query)
        page.keyboard.press("Enter")
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1500)
        for _ in range(4):                      # show infinite scroll
            page.mouse.wheel(0, 700)
            page.wait_for_timeout(700)
        page.mouse.wheel(0, -4000)
        page.wait_for_timeout(600)

        page.locator("#grid .card").nth(1).click()   # open an image
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1200)
        page.click("text=Copy prompt")
        page.wait_for_timeout(900)
        page.mouse.wheel(0, 900)                 # similar images
        page.wait_for_timeout(1500)

        if generate:
            page.goto(url.rstrip("/") + "/generate/", wait_until="networkidle")
            page.wait_for_timeout(600)
            type_slowly(page, "#gen-prompt", "a lighthouse on a cliff at sunset, oil painting", delay=40)
            page.click("#gen-submit")
            cut_start = time.monotonic() - t0 + 1.2   # keep ~1.2s of the loading state
            try:
                page.wait_for_selector("#result figure", timeout=60000)
                cut_end = time.monotonic() - t0 - 0.2
                if cut_end - cut_start > 1.0:
                    cut = (cut_start, cut_end)
            except Exception:
                print("Generation took over 60 s; the GIF ends on the waiting screen.")
            page.wait_for_timeout(2500)

        video = page.video.path()
        ctx.close()
        browser.close()

    to_gif(Path(video), out, width, fps, cut=cut)
    shutil.rmtree(tmp, ignore_errors=True)


def to_gif(video: Path, out: Path, width: int, fps: int, cut=None):
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out.parent.mkdir(parents=True, exist_ok=True)
    palette = out.with_suffix(".palette.png")
    scale = f"fps={fps},scale={width}:-1:flags=lanczos"

    if cut:
        s, e = cut
        trim = f"[0:v]split[v1][v2];[v1]trim=0:{s:.2f},setpts=PTS-STARTPTS[a];[v2]trim={e:.2f},setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0,{scale}"
        print(f"Trimming {e - s:.1f}s of generation wait time...")
    else:
        trim = f"[0:v]{scale}"

    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-filter_complex",
         f"{trim},palettegen=stats_mode=diff", str(palette)],
        check=True,
    )
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-i", str(palette), "-filter_complex",
         f"{trim}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5", str(out)],
        check=True,
    )
    palette.unlink(missing_ok=True)
    print(f"Saved {out} ({out.stat().st_size / 2**20:.1f} MB)")
    if out.stat().st_size > 10 * 2**20:
        print("Tip: over 10 MB loads slowly on GitHub; try --width 720 or --fps 8.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://visgen.onrender.com")
    ap.add_argument("--out", type=Path, default=Path("docs/demo.gif"))
    ap.add_argument("--query", default="castle on a hill at sunset")
    ap.add_argument("--no-generate", action="store_true", help="skip the Generate part")
    ap.add_argument("--width", type=int, default=880)
    ap.add_argument("--fps", type=int, default=10)
    a = ap.parse_args()
    record(a.url, a.out, a.query, not a.no_generate, a.width, a.fps)