from argparse import Namespace
from io import BytesIO
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Lock, Thread, Timer
from uuid import uuid4
import json
import re
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

import main as pipeline

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
VIDEOS_DIR = (BASE_DIR / "videos").resolve()
UPLOADS_DIR = VIDEOS_DIR / ".uploads"
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

DOWNLOAD_WINDOW_SECONDS = 60.0
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}

FALLBACK_LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#141619"/>
  <circle cx="32" cy="32" r="20" fill="none" stroke="#ea580c" stroke-width="5"/>
  <polygon points="27,23 41,32 27,41" fill="#fb923c"/>
</svg>"""

app = FastAPI(title="ReelTrex")

JOBS: dict[str, dict] = {}
TIMERS: dict[str, Timer] = {}
JOBS_LOCK = Lock()
SRT_TIME_RE = re.compile(
    r"(\d{2}:\d{2}:\d{2}),(\d{3})(\s*-->\s*)(\d{2}:\d{2}:\d{2}),(\d{3})"
)


def resolve_logo_file() -> Path | None:
    if not STATIC_DIR.is_dir():
        return None
    preferred_stems = [
        "Fiery T-Rex Film Reel Logo",
        "logo",
        "reeltrex-logo",
        "favicon",
    ]
    for stem in preferred_stems:
        for ext in IMAGE_EXTS:
            candidate = STATIC_DIR / f"{stem}{ext}"
            if candidate.is_file():
                return candidate

    for path in sorted(STATIC_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            return path
    return None


def logo_response() -> Response:
    logo_path = resolve_logo_file()
    if logo_path is None:
        return Response(content=FALLBACK_LOGO_SVG, media_type="image/svg+xml")
    media_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
    }
    media_type = media_map.get(logo_path.suffix.lower(), "application/octet-stream")
    return FileResponse(logo_path, media_type=media_type)


def resized_icon_response(size: int) -> Response:
    logo_path = resolve_logo_file()
    if logo_path is None:
        return Response(content=FALLBACK_LOGO_SVG, media_type="image/svg+xml")
    try:
        from PIL import Image

        with Image.open(logo_path) as img:
            rgba = img.convert("RGBA")
            canvas = Image.new("RGBA", (size, size), (20, 22, 25, 255))
            rgba.thumbnail((size, size), Image.Resampling.LANCZOS)
            offset = ((size - rgba.width) // 2, (size - rgba.height) // 2)
            canvas.paste(rgba, offset, rgba)
            buf = BytesIO()
            canvas.convert("RGB").save(buf, format="PNG")
            return Response(content=buf.getvalue(), media_type="image/png")
    except Exception:
        return logo_response()


def set_job(job_id: str, **updates) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(updates)


def get_job_snapshot(job_id: str) -> dict | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job is not None else None


def cleanup_job_storage(job_id: str) -> None:
    with JOBS_LOCK:
        timer = TIMERS.pop(job_id, None)
    if timer is not None:
        timer.cancel()

    snap = get_job_snapshot(job_id)
    run_name = snap.get("run_name") if snap else None

    upload_folder = (UPLOADS_DIR / job_id).resolve()
    if upload_folder.is_relative_to(UPLOADS_DIR) and upload_folder.exists():
        rmtree(upload_folder, ignore_errors=True)

    if run_name:
        run_folder = (VIDEOS_DIR / run_name).resolve()
        if run_folder.is_relative_to(VIDEOS_DIR) and run_folder.exists():
            rmtree(run_folder, ignore_errors=True)

    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["cleaned_up"] = True
            JOBS[job_id]["expires_at"] = None
            JOBS[job_id]["manifest"] = None


def schedule_expiry(job_id: str, delay_seconds: float = DOWNLOAD_WINDOW_SECONDS) -> float:
    expires_at = time.time() + delay_seconds
    with JOBS_LOCK:
        old_timer = TIMERS.pop(job_id, None)
        if old_timer is not None:
            old_timer.cancel()
        if job_id in JOBS:
            JOBS[job_id]["expires_at"] = expires_at
        timer = Timer(delay_seconds, cleanup_job_storage, args=(job_id,))
        timer.daemon = True
        TIMERS[job_id] = timer
        timer.start()
    return expires_at


def prepare_local_bundle(
    upload_dir: Path,
    video_files: list[tuple[str, bytes]],
    captions_bytes: tuple[str, bytes] | None,
) -> tuple[Path, Path | None, list[pipeline.ArchiveClip]]:
    if not video_files:
        raise HTTPException(status_code=400, detail="Select at least one local video file.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_videos: list[Path] = []
    for idx, (filename, content) in enumerate(video_files):
        safe_name = Path(filename).name or f"clip_{idx}.mp4"
        dest = upload_dir / f"{idx:02d}_{safe_name}"
        dest.write_bytes(content)
        saved_videos.append(dest)

    captions_path: Path | None = None
    if captions_bytes is not None:
        cap_name, cap_data = captions_bytes
        safe_cap = Path(cap_name).name or "captions.srt"
        captions_path = upload_dir / safe_cap
        captions_path.write_bytes(cap_data)

    if len(saved_videos) == 1:
        return saved_videos[0], captions_path, []

    combined = upload_dir / "combined_local_input.mp4"
    ranges: list[tuple[Path, int, int | None, float, float]] = []
    sources: list[pipeline.ArchiveClip] = []
    at = 0

    for vpath in saved_videos:
        duration, vi, ai, _ = pipeline.video_info(vpath)
        sec_len = max(1, round(duration))
        ranges.append((vpath, vi, ai, 0.0, float(sec_len)))
        sources.append(
            pipeline.ArchiveClip(
                episode=vpath.stem,
                start=0,
                end=sec_len,
                at=at,
            )
        )
        at += sec_len

    pipeline.write_clips(ranges, combined, 640, 360, True)
    return combined, captions_path, sources


def build_namespace(
    links: list[str],
    video_path: Path | None,
    captions_path: Path | None,
    local_sources: list[pipeline.ArchiveClip],
    budget: float | None,
    min_clip: float | None,
    max_clip: float | None,
    visual_weight: float,
    transcribe: str | None,
) -> Namespace:
    clips = pipeline.order_clips(
        [pipeline.read_link(link) for link in links if link.strip()]
    )
    archive_id = None
    source_offset = 0.0

    if clips:
        episodes = {clip.episode for clip, _ in clips}
        archive_id = clips[0][0].episode if len(episodes) == 1 else None
        source_offset = float(clips[0][1])

    effective_total_sec = (
        sum(clip.end - start for clip, start in clips)
        if clips
        else sum(src.end - src.start for src in local_sources)
    )

    if budget is None:
        if clips:
            budget = min(60.0, max(0.5, 0.3 * effective_total_sec))
        elif local_sources:
            budget = min(90.0, max(0.5, 0.35 * effective_total_sec))
        else:
            budget = 90.0

    if min_clip is None:
        min_clip = min(8.0, budget)
    if max_clip is None:
        max_clip = 24.0 if clips else 26.0

    if not 0.5 <= min_clip <= max_clip or not min_clip <= budget:
        raise ValueError("Use 0.5 <= min_clip <= max_clip and budget >= min_clip.")
    if not 0.0 <= visual_weight <= 1.0:
        raise ValueError("Use visual_weight in [0, 1].")
    if captions_path is not None and transcribe:
        raise ValueError("Choose either an uploaded caption file or Whisper transcription.")

    return Namespace(
        video=video_path,
        clips=clips,
        captions=captions_path,
        output=VIDEOS_DIR,
        budget=float(budget),
        min_clip=float(min_clip),
        max_clip=float(max_clip),
        caption_gap=4.5,
        visual_weight=float(visual_weight),
        exclude=None,
        reference=None,
        archive_id=archive_id,
        caption_offset=0.0,
        source_offset=source_offset,
        transcribe=transcribe or None,
    )


def run_job(job_id: str, args: Namespace, prebuilt_sources: list[pipeline.ArchiveClip]) -> None:
    try:
        set_job(job_id, status="running", progress=10, stage="Preparing input video")
        with pipeline.reserve_name(VIDEOS_DIR, pipeline.output_name(args)) as name:
            output = VIDEOS_DIR / name
            with TemporaryDirectory(prefix=".reel-", dir=VIDEOS_DIR) as folder:
                work = Path(folder)
                stage = work / "result"
                stage.mkdir()
                source = args.video
                sources = list(prebuilt_sources)

                if args.clips:
                    set_job(
                        job_id,
                        progress=25,
                        stage=f"Downloading and joining {len(args.clips)} clip(s)",
                    )
                    source = work / f"{name}_input.mp4"
                    sources = pipeline.join_clips(args.clips, source)

                set_job(
                    job_id,
                    progress=55,
                    stage="Analyzing speech, motion, cuts, and rendering reel",
                )
                duration, clip_count, evaluation = pipeline.generate_reel(
                    args, source, stage, name, sources
                )
                if args.clips:
                    source.rename(stage / source.name)

                set_job(job_id, progress=92, stage="Finalizing output files")
                stage.rename(output)

        upload_folder = (UPLOADS_DIR / job_id).resolve()
        if upload_folder.is_relative_to(UPLOADS_DIR) and upload_folder.exists():
            rmtree(upload_folder, ignore_errors=True)

        manifest_path = output / f"{name}_segments.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        has_input = (output / f"{name}_input.mp4").is_file()
        expires_at = schedule_expiry(job_id, DOWNLOAD_WINDOW_SECONDS)
        set_job(
            job_id,
            status="done",
            progress=100,
            stage="Complete",
            run_name=name,
            duration=round(float(duration), 3),
            clip_count=int(clip_count),
            evaluation=evaluation,
            has_input=has_input,
            expires_at=expires_at,
            manifest=manifest,
        )
    except Exception as exc:
        upload_folder = (UPLOADS_DIR / job_id).resolve()
        if upload_folder.is_relative_to(UPLOADS_DIR) and upload_folder.exists():
            rmtree(upload_folder, ignore_errors=True)
        set_job(job_id, status="error", progress=0, stage="Failed", error=str(exc))


def parse_optional_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid numeric value: {raw}") from exc


def srt_to_vtt(srt_text: str) -> str:
    converted = SRT_TIME_RE.sub(r"\1.\2\3\4.\5", srt_text.replace("\r\n", "\n"))
    return "WEBVTT\n\n" + converted.lstrip("\ufeff")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.png")
@app.get("/favicon.ico")
@app.get("/static/logo.png")
def serve_logo_and_icon():
    return logo_response()


@app.get("/manifest.webmanifest")
def serve_manifest():
    return FileResponse(
        STATIC_DIR / "manifest.webmanifest",
        media_type="application/manifest+json",
    )


@app.get("/sw.js")
def serve_sw():
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


@app.get("/icons/icon-192.png")
def serve_icon_192():
    return resized_icon_response(192)


@app.get("/icons/icon-512.png")
def serve_icon_512():
    return resized_icon_response(512)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/defaults")
def get_defaults():
    default_links = [
        f"https://archive.org/details/{pipeline.EPISODE}/start/{start}/end/{start + pipeline.MINUTE}"
        for start in pipeline.STARTS
    ]
    return {
        "default_links": default_links,
        "visual_weight": 0.20,
    }


@app.post("/api/jobs")
async def create_job(
    mode: str = Form("local"),
    archive_links: str = Form(""),
    budget: str = Form(""),
    min_clip: str = Form(""),
    max_clip: str = Form(""),
    visual_weight: str = Form("0.20"),
    transcribe: str = Form(""),
    videos: list[UploadFile] = File(default=[]),
    captions: UploadFile | None = File(None),
):
    job_id = uuid4().hex[:12]
    upload_dir = UPLOADS_DIR / job_id
    video_path: Path | None = None
    captions_path: Path | None = None
    local_sources: list[pipeline.ArchiveClip] = []
    links: list[str] = []

    if mode == "local":
        valid_videos = [
            (f.filename or "clip.mp4", await f.read())
            for f in videos
            if f and f.filename
        ]
        cap_bundle = None
        if captions and captions.filename:
            cap_bundle = (captions.filename, await captions.read())
        video_path, captions_path, local_sources = prepare_local_bundle(
            upload_dir, valid_videos, cap_bundle
        )
    else:
        links = [line.strip() for line in archive_links.splitlines() if line.strip()]
        if not links:
            links = [
                f"https://archive.org/details/{pipeline.EPISODE}/start/{start}/end/{start + pipeline.MINUTE}"
                for start in pipeline.STARTS
            ]

    budget_val = parse_optional_float(budget)
    min_clip_val = parse_optional_float(min_clip)
    max_clip_val = parse_optional_float(max_clip)
    visual_weight_val = parse_optional_float(visual_weight)

    try:
        args = build_namespace(
            links=links,
            video_path=video_path,
            captions_path=captions_path,
            local_sources=local_sources,
            budget=budget_val,
            min_clip=min_clip_val,
            max_clip=max_clip_val,
            visual_weight=0.20 if visual_weight_val is None else visual_weight_val,
            transcribe=transcribe.strip() or None,
        )
    except ValueError as exc:
        if upload_dir.exists():
            rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "progress": 5,
            "stage": "Queued",
            "run_name": None,
            "duration": None,
            "clip_count": None,
            "has_input": False,
            "cleaned_up": False,
            "expires_at": None,
            "error": None,
            "manifest": None,
        }

    Thread(target=run_job, args=(job_id, args, local_sources), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = get_job_snapshot(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/api/jobs/{job_id}/vtt")
def get_job_vtt(job_id: str):
    job = get_job_snapshot(job_id)
    if not job or job.get("status") != "done" or job.get("cleaned_up"):
        raise HTTPException(status_code=404, detail="Subtitles not available.")
    name = job["run_name"]
    srt_path = VIDEOS_DIR / name / f"{name}_reel.srt"
    if not srt_path.is_file():
        raise HTTPException(status_code=404, detail="SRT file not found.")
    vtt_text = srt_to_vtt(srt_path.read_text(encoding="utf-8"))
    return PlainTextResponse(vtt_text, media_type="text/vtt; charset=utf-8")


@app.get("/api/jobs/{job_id}/files/{kind}")
def get_job_file(job_id: str, kind: str):
    job = get_job_snapshot(job_id)
    if not job or job.get("status") != "done" or job.get("cleaned_up"):
        raise HTTPException(status_code=404, detail="File not available or already deleted.")
    name = job["run_name"]
    mapping = {
        "reel": (f"{name}_reel.mp4", "video/mp4"),
        "srt": (f"{name}_reel.srt", "application/x-subrip"),
        "json": (f"{name}_segments.json", "application/json"),
        "input": (f"{name}_input.mp4", "video/mp4"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=400, detail="Unknown file kind.")
    filename, media_type = mapping[kind]
    path = VIDEOS_DIR / name / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found on server.")

    return FileResponse(path, media_type=media_type, filename=filename)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if get_job_snapshot(job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    cleanup_job_storage(job_id)
    return {"deleted": True, "job_id": job_id}