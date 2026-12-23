"""FastAPI backend for Sonora Studio — All-Format Audio to Motion-Graphics Video App."""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio_engine import (
    SUPPORTED_EXTENSIONS,
    analyze_audio_envelope,
    extract_browser_mp3,
    normalize_to_wav,
    probe_audio,
)
from image_service import generate_scene_image
from planner import (
    build_word_timings,
    enhance_scenes_with_openai,
    plan_scenes,
    transcribe_with_openai,
)
from renderer import ASPECT_DIMENSIONS, THEMES, render_project_video

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
RENDERS_DIR = DATA_DIR / "renders"
IMAGES_DIR = DATA_DIR / "images"
STATIC_DIR = BASE_DIR / "static"
DEMO_DIR = STATIC_DIR / "assets" / "demo"

for d in (UPLOADS_DIR, RENDERS_DIR, IMAGES_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Sonora Studio", version="1.0.0")

# In-memory store (easy to swap for SQLite/Postgres in production SaaS)
PROJECTS: dict[str, dict[str, Any]] = {}
JOBS: dict[str, dict[str, Any]] = {}

DEMO_SCRIPT = (
    "Every voice note, podcast, and audio track holds a story waiting to be seen. "
    "Instead of posting a static waveform, Sonora automatically reads what you say. "
    "It builds animated motion graphics, matching pictures, and live kinetic captions. "
    "Growth jumps 3x when viewers can both hear and watch your message unfold. "
    "Export clean HD video for YouTube, Reels, TikTok, or client campaigns in seconds."
)

DEMO_IMAGES = [
    "/static/assets/demo/creator_desk.jpg",
    "/static/assets/demo/soundwave_art.jpg",
    "/static/assets/demo/city_growth.jpg",
]


def _resolve_asset_path(url: str) -> Path | None:
    if not url:
        return None
    if url.startswith("/static/"):
        rel = url[len("/static/"):]
        path = (STATIC_DIR / rel).resolve()
        if str(path).startswith(str(STATIC_DIR.resolve())) and path.exists():
            return path
    if url.startswith("/media/images/"):
        name = Path(url).name
        path = (IMAGES_DIR / name).resolve()
        if path.exists():
            return path
    return None


def _bootstrap_demo_project() -> dict[str, Any]:
    demo_id = "demo-story"
    if demo_id in PROJECTS:
        return PROJECTS[demo_id]

    demo_mp3 = DEMO_DIR / "demo_story.mp3"
    demo_wav = UPLOADS_DIR / "demo_story.wav"
    if not demo_wav.exists() and demo_mp3.exists():
        normalize_to_wav(demo_mp3, demo_wav)

    meta = probe_audio(demo_mp3)
    envelope = analyze_audio_envelope(demo_wav, waveform_points=140, fps=24, num_bands=24)
    scenes = plan_scenes(
        transcript=DEMO_SCRIPT,
        duration=meta["duration"],
        pause_points=envelope["pause_points"],
        demo_images=[],
    )
    # Assign our 3 curated generated images cleanly across the demo scenes
    image_map = {
        0: DEMO_IMAGES[0],  # creator_desk.jpg
        2: DEMO_IMAGES[1],  # soundwave_art.jpg
        3: DEMO_IMAGES[2],  # city_growth.jpg
    }
    for i, s in enumerate(scenes):
        if i in image_map:
            s["image_url"] = image_map[i]
            s["layout"] = "photo_blend"
        else:
            s["image_url"] = ""
            s["layout"] = "stat_hero" if s.get("stat") else "motion_stage"

    project = {
        "id": demo_id,
        "title": "Voice to Visual Story",
        "filename": "demo_story.mp3",
        "audio_url": "/static/assets/demo/demo_story.mp3",
        "wav_path": str(demo_wav),
        "meta": meta,
        "transcript": DEMO_SCRIPT,
        "transcription_source": "demo_script",
        "waveform": envelope["waveform"],
        "envelope": envelope,
        "scenes": scenes,
        "theme": "obsidian_brass",
        "aspect_ratio": "16:9",
        "show_captions": True,
        "show_bars": True,
        "show_progress": True,
        "last_render_url": "",
    }
    PROJECTS[demo_id] = project
    return project


def _public_project(proj: dict[str, Any]) -> dict[str, Any]:
    """Return client-safe project JSON without bulky per-frame FFT arrays."""
    return {
        "id": proj["id"],
        "title": proj["title"],
        "filename": proj["filename"],
        "audio_url": proj["audio_url"],
        "meta": proj["meta"],
        "transcript": proj["transcript"],
        "transcription_source": proj["transcription_source"],
        "waveform": proj["waveform"],
        "scenes": proj["scenes"],
        "theme": proj["theme"],
        "aspect_ratio": proj["aspect_ratio"],
        "show_captions": proj["show_captions"],
        "show_bars": proj["show_bars"],
        "show_progress": proj["show_progress"],
        "last_render_url": proj.get("last_render_url", ""),
    }


class ReplanRequest(BaseModel):
    transcript: str = ""
    title: str | None = None
    theme: str | None = None
    aspect_ratio: str | None = None


class SceneUpdate(BaseModel):
    id: str
    headline: str | None = None
    badge: str | None = None
    text: str | None = None
    graphic: str | None = None
    stat: str | None = None
    image_url: str | None = None
    image_prompt: str | None = None
    start: float | None = None
    end: float | None = None


class ProjectUpdateRequest(BaseModel):
    title: str | None = None
    theme: str | None = None
    aspect_ratio: str | None = None
    show_captions: bool | None = None
    show_bars: bool | None = None
    show_progress: bool | None = None
    scenes: list[dict[str, Any]] | None = None


class GenerateImageRequest(BaseModel):
    prompt: str = Field(min_length=3)
    provider: str = "auto"


class RenderRequest(BaseModel):
    theme: str = "obsidian_brass"
    aspect_ratio: str = "16:9"
    fps: int = 24
    show_captions: bool = True
    show_bars: bool = True
    show_progress: bool = True
    scenes: list[dict[str, Any]] | None = None
    title: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    return {
        "supported_formats": sorted(ext.lstrip(".").upper() for ext in SUPPORTED_EXTENSIONS),
        "themes": list(THEMES.keys()),
        "aspect_ratios": {k: {"w": v[0], "h": v[1]} for k, v in ASPECT_DIMENSIONS.items()},
        "openai_enabled": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "ffmpeg_ready": shutil.which("ffmpeg") is not None,
    }


@app.get("/api/projects/demo")
def get_demo_project() -> dict[str, Any]:
    return _public_project(_bootstrap_demo_project())


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    proj = PROJECTS.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    return _public_project(proj)


@app.post("/api/upload")
async def upload_audio(
    file: UploadFile = File(...),
    transcript: str = Form(""),
    title: str = Form(""),
    auto_transcribe: bool = Form(True),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(file.filename).suffix.lower() or ".mp3"
    project_id = uuid.uuid4().hex[:10]
    raw_path = UPLOADS_DIR / f"{project_id}_raw{ext}"
    wav_path = UPLOADS_DIR / f"{project_id}.wav"
    mp3_path = UPLOADS_DIR / f"{project_id}.mp3"

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        raw_path.write_bytes(content)

        meta = probe_audio(raw_path)
        normalize_to_wav(raw_path, wav_path)
        extract_browser_mp3(wav_path, mp3_path)
        envelope = analyze_audio_envelope(wav_path, waveform_points=140, fps=24, num_bands=24)

        final_transcript = transcript.strip()
        whisper_segments = None
        source = "user_script" if final_transcript else "auto_draft"

        if auto_transcribe and not final_transcript:
            whisper = transcribe_with_openai(mp3_path)
            if whisper and whisper.get("text"):
                final_transcript = str(whisper["text"]).strip()
                whisper_segments = whisper.get("segments")
                source = "openai_whisper"

        scenes = plan_scenes(
            transcript=final_transcript,
            duration=meta["duration"],
            pause_points=envelope["pause_points"],
            whisper_segments=whisper_segments,
        )
        if source == "openai_whisper":
            scenes = enhance_scenes_with_openai(scenes)

        project = {
            "id": project_id,
            "title": (title.strip() or Path(file.filename).stem.replace("_", " ").replace("-", " ").title())[:48],
            "filename": file.filename,
            "audio_url": f"/media/uploads/{mp3_path.name}",
            "wav_path": str(wav_path),
            "meta": meta,
            "transcript": final_transcript or " ".join(s["text"] for s in scenes),
            "transcription_source": source,
            "waveform": envelope["waveform"],
            "envelope": envelope,
            "scenes": scenes,
            "theme": "obsidian_brass",
            "aspect_ratio": "16:9",
            "show_captions": True,
            "show_bars": True,
            "show_progress": True,
            "last_render_url": "",
        }
        PROJECTS[project_id] = project
        return _public_project(project)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projects/{project_id}/replan")
def replan_project(project_id: str, payload: ReplanRequest) -> dict[str, Any]:
    proj = PROJECTS.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")

    scenes = plan_scenes(
        transcript=payload.transcript,
        duration=float(proj["meta"]["duration"]),
        pause_points=proj["envelope"].get("pause_points"),
    )
    scenes = enhance_scenes_with_openai(scenes)
    proj["transcript"] = payload.transcript.strip() or " ".join(s["text"] for s in scenes)
    proj["transcription_source"] = "user_script"
    proj["scenes"] = scenes
    if payload.title:
        proj["title"] = payload.title.strip()[:48]
    if payload.theme in THEMES:
        proj["theme"] = payload.theme
    if payload.aspect_ratio in ASPECT_DIMENSIONS:
        proj["aspect_ratio"] = payload.aspect_ratio
    return _public_project(proj)


@app.put("/api/projects/{project_id}")
def update_project(project_id: str, payload: ProjectUpdateRequest) -> dict[str, Any]:
    proj = PROJECTS.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    if payload.title is not None:
        proj["title"] = payload.title.strip()[:48]
    if payload.theme in THEMES:
        proj["theme"] = payload.theme
    if payload.aspect_ratio in ASPECT_DIMENSIONS:
        proj["aspect_ratio"] = payload.aspect_ratio
    if payload.show_captions is not None:
        proj["show_captions"] = payload.show_captions
    if payload.show_bars is not None:
        proj["show_bars"] = payload.show_bars
    if payload.show_progress is not None:
        proj["show_progress"] = payload.show_progress
    if payload.scenes is not None:
        for s in payload.scenes:
            s["words"] = build_word_timings(str(s.get("text", "")), float(s.get("start", 0)), float(s.get("end", 1)))
        proj["scenes"] = payload.scenes
    return _public_project(proj)


@app.post("/api/projects/{project_id}/scenes/{scene_id}/generate-image")
def api_generate_scene_image(project_id: str, scene_id: str, payload: GenerateImageRequest) -> dict[str, Any]:
    proj = PROJECTS.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    scene = next((s for s in proj["scenes"] if s["id"] == scene_id), None)
    if not scene:
        raise HTTPException(status_code=404, detail="Scene not found")

    w, h = ASPECT_DIMENSIONS.get(proj.get("aspect_ratio", "16:9"), (1280, 720))
    img_path = generate_scene_image(
        prompt=payload.prompt,
        output_dir=IMAGES_DIR,
        scene_id=f"{project_id}_{scene_id}",
        width=w,
        height=h,
        provider=payload.provider,
    )
    if not img_path:
        raise HTTPException(status_code=500, detail="Could not generate scene artwork.")
    url = f"/media/images/{img_path.name}"
    scene["image_url"] = url
    scene["image_prompt"] = payload.prompt
    scene["layout"] = "photo_blend"
    return {"scene_id": scene_id, "image_url": url}


@app.post("/api/projects/{project_id}/scenes/{scene_id}/upload-image")
async def api_upload_scene_image(project_id: str, scene_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    proj = PROJECTS.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    scene = next((s for s in proj["scenes"] if s["id"] == scene_id), None)
    if not scene:
        raise HTTPException(status_code=404, detail="Scene not found")

    ext = Path(file.filename or "scene.jpg").suffix.lower() or ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=400, detail="Upload a JPG, PNG, or WEBP image.")
    out_path = IMAGES_DIR / f"{project_id}_{scene_id}_{uuid.uuid4().hex[:6]}{ext}"
    out_path.write_bytes(await file.read())
    url = f"/media/images/{out_path.name}"
    scene["image_url"] = url
    scene["layout"] = "photo_blend"
    return {"scene_id": scene_id, "image_url": url}


def _run_render_job(job_id: str, project_id: str, req: RenderRequest) -> None:
    job = JOBS[job_id]
    proj = PROJECTS[project_id]
    try:
        job["status"] = "rendering"
        job["progress"] = 3.0
        job["message"] = "Preparing frames and audio tracks..."

        scenes = req.scenes if req.scenes is not None else proj["scenes"]
        for s in scenes:
            s["words"] = build_word_timings(str(s.get("text", "")), float(s.get("start", 0)), float(s.get("end", 1)))
        proj["scenes"] = scenes

        out_name = f"{project_id}_{req.aspect_ratio.replace(':', 'x')}_{uuid.uuid4().hex[:6]}.mp4"
        out_path = RENDERS_DIR / out_name

        def on_progress(pct: float, msg: str) -> None:
            job["progress"] = round(pct, 1)
            job["message"] = msg

        render_project_video(
            audio_wav=Path(proj["wav_path"]),
            output_mp4=out_path,
            scenes=scenes,
            envelope=proj["envelope"],
            resolve_image_path=_resolve_asset_path,
            theme_name=req.theme,
            aspect_ratio=req.aspect_ratio,
            fps=max(15, min(30, req.fps)),
            show_captions=req.show_captions,
            show_bars=req.show_bars,
            show_progress=req.show_progress,
            project_title=(req.title or proj["title"]),
            progress_cb=on_progress,
        )

        url = f"/media/renders/{out_name}"
        proj["last_render_url"] = url
        job["status"] = "done"
        job["progress"] = 100.0
        job["message"] = "MP4 video exported successfully."
        job["video_url"] = url
        job["size_bytes"] = out_path.stat().st_size
    except Exception as exc:
        job["status"] = "error"
        job["message"] = str(exc)


@app.post("/api/projects/{project_id}/render")
def start_render(project_id: str, req: RenderRequest) -> dict[str, Any]:
    if project_id not in PROJECTS:
        raise HTTPException(status_code=404, detail="Project not found")
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "job_id": job_id,
        "project_id": project_id,
        "status": "queued",
        "progress": 0.0,
        "message": "Queued for rendering...",
        "video_url": "",
        "size_bytes": 0,
    }
    thread = threading.Thread(target=_run_render_job, args=(job_id, project_id, req), daemon=True)
    thread.start()
    return JOBS[job_id]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/media/uploads", StaticFiles(directory=UPLOADS_DIR), name="media_uploads")
app.mount("/media/renders", StaticFiles(directory=RENDERS_DIR), name="media_renders")
app.mount("/media/images", StaticFiles(directory=IMAGES_DIR), name="media_images")


@app.exception_handler(Exception)
async def global_err_handler(_, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})
