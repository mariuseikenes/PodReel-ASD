from pydantic import BaseModel, Field

CLIP_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"


class DetectRequest(BaseModel):
    clip_url: str  # Signed S3 URL
    clip_id: str = Field(pattern=CLIP_ID_PATTERN)
    clip_ext: str
    start: int
    end: int


class Proc(BaseModel):
    x: float
    y: float
    s: float


class Detection(BaseModel):
    trackId: int
    score: float  # Raw ASD score, not a probability
    proc: Proc


class DetectedFrame(BaseModel):
    frame: int
    detections: list[Detection]


class DetectResponse(BaseModel):
    frames: list[DetectedFrame]
