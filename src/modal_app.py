# modal_app.py
import modal

from podreel_asd.services.probe import probe_video

app = modal.App("lr-asd-podreel")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsm6", "libxext6")  # cv2/av deps
    .pip_install(
        "torch",
        "torchvision",
        "torchaudio",
        "numpy",
        "tqdm",
        "opencv-python-headless",
        "scipy",
        "scikit-learn",
        "gdown",
        "httpx",
        "mediapipe",
        "pandas",
        "python_speech_features",  # whatever LR-ASD needs
    )
    .add_local_dir("src/podreel_asd", remote_path="/root/podreel_asd")
)

# Bake/download model weights into the image once, at build time,
# instead of on every cold start.
weights_vol = modal.Volume.from_name("lr-asd-weights", create_if_missing=True)


CLIP_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"


@app.function(
    image=image,
    # A10G, not L4: L4 capacity was unavailable for best-effort accounts
    # (inputs sat "Pending" on Modal's dashboard 10-15+ minutes before
    # running). A10G scheduled in ~6s in the same test window.
    gpu="A10G",
    timeout=600,
    scaledown_window=60,
    max_containers=2,
)
def run_pipeline_gpu(clip_id: str, video_bytes: bytes) -> list:
    import pathlib
    import re
    import sys
    import tempfile
    import uuid

    if not isinstance(clip_id, str) or not re.fullmatch(CLIP_ID_PATTERN, clip_id):
        raise ValueError(f"Invalid clip_id: {clip_id!r}")

    sys.path.insert(0, "/root")
    from podreel_asd.asd_core.columbia_pipeline import run_pipeline
    from podreel_asd.services.format import format_detection

    with tempfile.TemporaryDirectory() as tmp_dir:
        base_dir = pathlib.Path(tmp_dir).resolve()
        work_stem = uuid.uuid4().hex
        work_dir = (base_dir / work_stem).resolve()
        input_path = (base_dir / f"{work_stem}.mp4").resolve()

        if not work_dir.is_relative_to(base_dir) or not input_path.is_relative_to(
            base_dir
        ):
            raise ValueError("Resolved pipeline path escapes temporary directory")

        work_dir.mkdir(parents=True)
        input_path.write_bytes(video_bytes)
        probe_video(input_path)
        frame_count = 0
        try:
            run_pipeline(work_stem, str(base_dir), str(work_dir))
        finally:
            frames_dir = work_dir / "pyframes"
            frame_files = (
                sorted(path for path in frames_dir.iterdir() if path.is_file())
                if frames_dir.is_dir()
                else []
            )
            frame_count = len(frame_files)
        return format_detection(str(work_dir), frame_count)
