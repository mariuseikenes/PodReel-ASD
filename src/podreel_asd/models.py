from pydantic import BaseModel, Field, field_validator

from podreel_asd.validation import CLIP_ID_REGEX, validate_clip_id


class DetectRequest(BaseModel):
    clip_url: str  # Signed S3 URL
    clip_id: str = Field(min_length=1, max_length=128, pattern=CLIP_ID_REGEX)
    clip_ext: str
    start: int
    end: int

    @field_validator("clip_id")
    @classmethod
    def check_clip_id(cls, value: str) -> str:
        return validate_clip_id(value)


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
