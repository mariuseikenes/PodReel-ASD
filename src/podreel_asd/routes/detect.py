# app/routes/detect.py

from enum import Enum
import tempfile
import time
import uuid
from typing import Optional
import asyncio
import modal
from pydantic import BaseModel, Field

from podreel_asd.asd_core.columbia_pipeline import run_pipeline
from podreel_asd.models import DetectRequest, DetectResponse
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pathlib import Path
from podreel_asd.services.format import format_detection

router = APIRouter()
MAX_CONCURRENT_JOBS = 2
pipeline_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
JOBS_TTL_SECONDS = 60 * 60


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


async def process_clip(job_id: str, req: DetectRequest):
    async with pipeline_semaphore:
        jobs[job_id].status = JobStatus.running
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                input_path = Path(tmp_dir) / f"{uuid.uuid4().hex}.mp4"
                command = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    req.clip_url,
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
                    str(input_path),
                ]
                proc = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr = await proc.communicate()
                if proc.returncode != 0:
                    raise RuntimeError(f"ffmpeg failed: {stderr.decode()}")

                video_bytes = input_path.read_bytes()

            segments = await _run_pipeline_gpu.remote.aio(req.clip_id, video_bytes)

            jobs[job_id].result = DetectResponse(frames=segments)
            jobs[job_id].status = JobStatus.done

        except Exception as e:
            print(Exception, e)
            jobs[job_id].status = JobStatus.failed
            jobs[job_id].error = str(e)


@router.post("/detect-active-faces")
def detect_active_faces(req: DetectRequest, background_tasks: BackgroundTasks):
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
