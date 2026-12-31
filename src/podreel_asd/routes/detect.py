# app/routes/detect.py

import asyncio
from enum import Enum
import logging
from pathlib import Path
import re
import tempfile
import time
from typing import Optional
from urllib.parse import urljoin
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException
import httpx
import modal
from pydantic import BaseModel, Field

from podreel_asd.asd_core.columbia_pipeline import run_pipeline
from podreel_asd.config import validate_clip_url
from podreel_asd.models import DetectRequest, DetectResponse
from podreel_asd.services.format import format_detection

logger = logging.getLogger(__name__)

router = APIRouter()
MAX_CONCURRENT_JOBS = 2
pipeline_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
JOBS_TTL_SECONDS = 60 * 60
MAX_DOWNLOAD_REDIRECTS = 5
DOWNLOAD_TIMEOUT = httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0)
_SAFE_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,10}$")


class ClipPreprocessingError(RuntimeError):
    """Internal error raised when clip download or ffmpeg preprocessing fails."""


class JobStatus(str, Enum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"


class Job(BaseModel):
    status: JobStatus
    result: Optional[DetectResponse] = None
    error: Optional[str] = None
    created_at: float = Field(default_factory=time.time)


jobs: dict[str, Job] = {}

_run_pipeline_gpu = modal.Function.from_name("lr-asd-podreel", "run_pipeline_gpu")


def prune_finished_jobs() -> None:
    cutoff = time.time() - JOBS_TTL_SECONDS
    for job_id in [
        job_id
        for job_id, job in jobs.items()
        if job.status in (JobStatus.done, JobStatus.failed) and job.created_at < cutoff
    ]:
        jobs.pop(job_id, None)


def _sanitize_clip_ext(clip_ext: str) -> str:
    cleaned = clip_ext.lstrip(".")
    if _SAFE_EXT_RE.fullmatch(cleaned):
        return cleaned.lower()
    return "mp4"


async def _download_clip(
    clip_url: str,
    dest_path: Path,
    max_redirects: int = MAX_DOWNLOAD_REDIRECTS,
) -> None:
    """Download clip via httpx, re-validating every redirect hop before connecting."""
    current_url = clip_url
    async with httpx.AsyncClient(follow_redirects=False, timeout=DOWNLOAD_TIMEOUT) as client:
        for _ in range(max_redirects + 1):
            await asyncio.to_thread(validate_clip_url, current_url)
            async with client.stream("GET", current_url) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ClipPreprocessingError("redirect missing location header")
                    current_url = urljoin(current_url, location)
                    continue

                response.raise_for_status()
                with dest_path.open("wb") as out_file:
                    async for chunk in response.aiter_bytes():
                        out_file.write(chunk)
                return

    raise ClipPreprocessingError("too many redirects while downloading clip")


async def process_clip(job_id: str, req: DetectRequest):
    async with pipeline_semaphore:
        jobs[job_id].status = JobStatus.running
        try:
            with tempfile.TemporaryDirectory(prefix="podreel_asd_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                source_ext = _sanitize_clip_ext(req.clip_ext)
                source_path = tmp_dir / f"source.{source_ext}"
                output_path = tmp_dir / "output.mp4"

                try:
                    await _download_clip(req.clip_url, source_path)
                except Exception as exc:
                    logger.error(
                        "Failed to download clip for job %s: %s",
                        job_id,
                        exc,
                    )
                    raise ClipPreprocessingError("clip download failed") from exc

                command = [
                    "ffmpeg",
                    "-y",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(source_path),
                    "-ss",
                    str(req.start / 1000),
                    "-t",
                    str((req.end - req.start) / 1000),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a?",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(output_path),
                ]
                proc = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr = await proc.communicate()
                if proc.returncode != 0:
                    logger.error(
                        "ffmpeg failed for job %s (exit %s): %s",
                        job_id,
                        proc.returncode,
                        stderr.decode(errors="replace"),
                    )
                    raise ClipPreprocessingError("ffmpeg failed")

                video_bytes = output_path.read_bytes()

            segments = await _run_pipeline_gpu.remote.aio(req.clip_id, video_bytes)

            jobs[job_id].result = DetectResponse(frames=segments)
            jobs[job_id].status = JobStatus.done

        except ClipPreprocessingError:
            jobs[job_id].status = JobStatus.failed
            jobs[job_id].error = "clip preprocessing failed"
        except Exception:
            logger.exception("Unexpected error processing job %s", job_id)
            jobs[job_id].status = JobStatus.failed
            jobs[job_id].error = "clip processing failed"


@router.post("/detect-active-faces")
def detect_active_faces(req: DetectRequest, background_tasks: BackgroundTasks):
    try:
        validate_clip_url(req.clip_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prune_finished_jobs()
    job_id = str(uuid.uuid4())
    jobs[job_id] = Job(status=JobStatus.pending)
    background_tasks.add_task(process_clip, job_id, req)
    return {"job_id": job_id}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job
