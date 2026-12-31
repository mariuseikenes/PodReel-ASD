import asyncio
import importlib
import pathlib
import sys
import types
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError


def _ensure_lightweight_pipeline_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub heavy ML modules if they are not installed in the test environment."""
    if "podreel_asd.asd_core.columbia_pipeline" not in sys.modules:
        stub_pipeline = types.ModuleType("podreel_asd.asd_core.columbia_pipeline")
        stub_pipeline.run_pipeline = lambda *args, **kwargs: None
        monkeypatch.setitem(
            sys.modules, "podreel_asd.asd_core.columbia_pipeline", stub_pipeline
        )
    if "podreel_asd.services.format" not in sys.modules:
        stub_format = types.ModuleType("podreel_asd.services.format")
        stub_format.format_detection = lambda folder, frame_count: []
        monkeypatch.setitem(sys.modules, "podreel_asd.services.format", stub_format)


@pytest.fixture
def detect_module(monkeypatch: pytest.MonkeyPatch):
    _ensure_lightweight_pipeline_stubs(monkeypatch)
    import podreel_asd.routes.detect as detect

    detect.jobs.clear()
    return detect


@pytest.fixture
def api_client(monkeypatch: pytest.MonkeyPatch, detect_module):
    import podreel_asd.main as main_mod

    # Prevent background tasks from invoking ffmpeg / Modal during API validation tests.
    monkeypatch.setattr(detect_module, "process_clip", AsyncMock())
    return TestClient(main_mod.app)


INVALID_CLIP_IDS = [
    "../canary",
    "/etc/passwd",
    "a/b",
    "a\\b",
    ".",
    "..",
    "",
    "clip 1",
    "clip\n",
    "clip.mp4",
    "a" * 129,
]

VALID_CLIP_IDS = [
    "V1StGXR8_Z5jdHi6B-myT",  # nanoid format used by podreel
    "550e8400-e29b-41d4-a716-446655440000",  # UUID
    "clip_123",
    "A",
    "a" * 128,
]


@pytest.mark.parametrize("bad_clip_id", INVALID_CLIP_IDS)
def test_detect_request_rejects_malformed_clip_id(bad_clip_id: str) -> None:
    from podreel_asd.models import DetectRequest

    with pytest.raises(ValidationError):
        DetectRequest(
            clip_id=bad_clip_id,
            clip_url="https://example.invalid/inert.mp4",
            clip_ext="mp4",
            start=0,
            end=1000,
        )


@pytest.mark.parametrize("good_clip_id", VALID_CLIP_IDS)
def test_detect_request_accepts_valid_clip_id(good_clip_id: str) -> None:
    from podreel_asd.models import DetectRequest

    req = DetectRequest(
        clip_id=good_clip_id,
        clip_url="https://example.invalid/inert.mp4",
        clip_ext="mp4",
        start=0,
        end=1000,
    )
    assert req.clip_id == good_clip_id


@pytest.mark.parametrize("bad_clip_id", INVALID_CLIP_IDS)
def test_post_detect_active_faces_returns_422_for_invalid_clip_id(
    api_client: TestClient, bad_clip_id: str
) -> None:
    payload = {
        "clip_id": bad_clip_id,
        "clip_url": "https://example.invalid/inert.mp4",
        "clip_ext": "mp4",
        "start": 0,
        "end": 1000,
    }
    response = api_client.post("/detect-active-faces", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize("good_clip_id", VALID_CLIP_IDS)
def test_post_detect_active_faces_accepts_valid_clip_id(
    api_client: TestClient, good_clip_id: str
) -> None:
    payload = {
        "clip_id": good_clip_id,
        "clip_url": "https://example.invalid/inert.mp4",
        "clip_ext": "mp4",
        "start": 0,
        "end": 1000,
    }
    response = api_client.post("/detect-active-faces", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "job_id" in body and isinstance(body["job_id"], str)


def test_process_clip_isolates_temp_path_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, detect_module
) -> None:
    from podreel_asd.models import DetectRequest

    captured: dict[str, object] = {}

    class FakeProc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_create_subprocess_exec(*cmd, **kwargs):
        output_path = pathlib.Path(cmd[-1])
        captured["output_path"] = output_path
        captured["tmp_dir"] = output_path.parent
        output_path.write_bytes(b"fake-mp4-bytes")
        return FakeProc()

    fake_remote_aio = AsyncMock(return_value=[])
    fake_gpu_fn = types.SimpleNamespace(
        remote=types.SimpleNamespace(aio=fake_remote_aio)
    )

    monkeypatch.setattr(
        detect_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec
    )
    monkeypatch.setattr(detect_module, "_run_pipeline_gpu", fake_gpu_fn)

    clip_id = "V1StGXR8_Z5jdHi6B-myT"
    job_id = "job-test-123"
    detect_module.jobs[job_id] = detect_module.Job(
        status=detect_module.JobStatus.pending
    )
    req = DetectRequest(
        clip_id=clip_id,
        clip_url="https://example.invalid/video.mp4",
        clip_ext="mp4",
        start=0,
        end=1000,
    )

    asyncio.run(detect_module.process_clip(job_id, req))

    output_path = captured["output_path"]
    tmp_dir = captured["tmp_dir"]
    assert isinstance(output_path, pathlib.Path)
    assert isinstance(tmp_dir, pathlib.Path)
    assert clip_id not in str(output_path)
    assert output_path.suffix == ".mp4"
    assert output_path.parent == tmp_dir
    assert not tmp_dir.exists()
    assert detect_module.jobs[job_id].status == detect_module.JobStatus.done
    fake_remote_aio.assert_awaited_once_with(clip_id, b"fake-mp4-bytes")


def test_process_clip_cleans_up_temp_dir_on_ffmpeg_failure(
    monkeypatch: pytest.MonkeyPatch, detect_module
) -> None:
    from podreel_asd.models import DetectRequest

    captured: dict[str, pathlib.Path] = {}

    class FailingProc:
        returncode = 1

        async def communicate(self):
            return b"", b"boom"

    async def fake_create_subprocess_exec(*cmd, **kwargs):
        output_path = pathlib.Path(cmd[-1])
        captured["tmp_dir"] = output_path.parent
        return FailingProc()

    monkeypatch.setattr(
        detect_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec
    )

    job_id = "job-fail-123"
    detect_module.jobs[job_id] = detect_module.Job(
        status=detect_module.JobStatus.pending
    )
    req = DetectRequest(
        clip_id="clip_valid_1",
        clip_url="https://example.invalid/video.mp4",
        clip_ext="mp4",
        start=0,
        end=1000,
    )

    asyncio.run(detect_module.process_clip(job_id, req))

    assert not captured["tmp_dir"].exists()
    assert detect_module.jobs[job_id].status == detect_module.JobStatus.failed


@pytest.mark.parametrize("bad_clip_id", INVALID_CLIP_IDS)
def test_run_pipeline_gpu_rejects_malformed_clip_id(
    monkeypatch: pytest.MonkeyPatch, bad_clip_id: str
) -> None:
    _ensure_lightweight_pipeline_stubs(monkeypatch)
    modal_app = importlib.import_module("modal_app")

    probe_called = False

    def fail_probe(path):
        nonlocal probe_called
        probe_called = True

    monkeypatch.setattr(modal_app, "probe_video", fail_probe)

    with pytest.raises(ValueError, match="Invalid clip_id"):
        modal_app.run_pipeline_gpu.local(bad_clip_id, b"video-bytes")

    assert not probe_called


def test_run_pipeline_gpu_isolates_paths_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_lightweight_pipeline_stubs(monkeypatch)
    modal_app = importlib.import_module("modal_app")

    captured: dict[str, object] = {}

    def fake_probe(path: pathlib.Path) -> None:
        captured["input_path"] = path
        assert path.exists()
        assert path.read_bytes() == b"video-bytes"

    def fake_run_pipeline(video_name: str, video_folder: str, output_dir: str) -> None:
        captured["video_name"] = video_name
        captured["video_folder"] = pathlib.Path(video_folder)
        captured["output_dir"] = pathlib.Path(output_dir)
        pyframes = pathlib.Path(output_dir) / "pyframes"
        pyframes.mkdir(parents=True, exist_ok=True)
        (pyframes / "000001.jpg").write_bytes(b"jpg")

    def fake_format_detection(folder: str, frame_count: int) -> list:
        captured["format_folder"] = pathlib.Path(folder)
        captured["frame_count"] = frame_count
        assert pathlib.Path(folder).exists()
        return [{"frame": 0, "detections": []}]

    monkeypatch.setattr(modal_app, "probe_video", fake_probe)
    monkeypatch.setattr(
        sys.modules["podreel_asd.asd_core.columbia_pipeline"],
        "run_pipeline",
        fake_run_pipeline,
    )
    monkeypatch.setattr(
        sys.modules["podreel_asd.services.format"],
        "format_detection",
        fake_format_detection,
    )

    clip_id = "V1StGXR8_Z5jdHi6B-myT"
    result = modal_app.run_pipeline_gpu.local(clip_id, b"video-bytes")

    assert result == [{"frame": 0, "detections": []}]
    base_dir = captured["video_folder"]
    output_dir = captured["output_dir"]
    input_path = captured["input_path"]
    assert isinstance(base_dir, pathlib.Path)
    assert isinstance(output_dir, pathlib.Path)
    assert isinstance(input_path, pathlib.Path)
    assert clip_id not in str(output_dir)
    assert clip_id not in str(input_path)
    assert output_dir.resolve().is_relative_to(base_dir.resolve())
    assert input_path.resolve().is_relative_to(base_dir.resolve())
    assert captured["frame_count"] == 1
    assert not base_dir.exists()


@pytest.mark.parametrize("failing_stage", ["probe", "pipeline"])
def test_run_pipeline_gpu_cleans_up_temp_dir_on_error(
    monkeypatch: pytest.MonkeyPatch, failing_stage: str
) -> None:
    _ensure_lightweight_pipeline_stubs(monkeypatch)
    modal_app = importlib.import_module("modal_app")

    captured_dir: dict[str, pathlib.Path] = {}

    def fake_probe(path: pathlib.Path) -> None:
        captured_dir["base_dir"] = path.parent
        if failing_stage == "probe":
            raise RuntimeError("probe failed")

    def fake_run_pipeline(video_name: str, video_folder: str, output_dir: str) -> None:
        captured_dir["base_dir"] = pathlib.Path(video_folder)
        if failing_stage == "pipeline":
            raise RuntimeError("pipeline failed")

    monkeypatch.setattr(modal_app, "probe_video", fake_probe)
    monkeypatch.setattr(
        sys.modules["podreel_asd.asd_core.columbia_pipeline"],
        "run_pipeline",
        fake_run_pipeline,
    )

    with pytest.raises(RuntimeError, match=f"{failing_stage} failed"):
        modal_app.run_pipeline_gpu.local("clip_valid_1", b"video-bytes")

    assert not captured_dir["base_dir"].exists()
