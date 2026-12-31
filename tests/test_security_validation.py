import asyncio
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from pydantic import ValidationError

from podreel_asd.models import DetectRequest
from podreel_asd.validation import validate_clip_id


def _ensure_stub_modules():
    """Provide lightweight stubs for heavy optional runtime deps when absent."""
    stubs = {}

    def _add_stub(name, attrs=None):
        if name in sys.modules:
            return
        try:
            importlib.import_module(name)
            return
        except ImportError:
            pass
        mod = types.ModuleType(name)
        for key, value in (attrs or {}).items():
            setattr(mod, key, value)
        sys.modules[name] = mod
        stubs[name] = mod

    class _DummyModalFunction:
        @staticmethod
        def from_name(*args, **kwargs):
            return MagicMock()

    class _DummyModalImage:
        @classmethod
        def debian_slim(cls, *args, **kwargs):
            return cls()

        def apt_install(self, *args, **kwargs):
            return self

        def pip_install(self, *args, **kwargs):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class _DummyModalVolume:
        @staticmethod
        def from_name(*args, **kwargs):
            return MagicMock()

    class _DummyModalApp:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, *args, **kwargs):
            def decorator(fn):
                return fn

            return decorator

    _add_stub(
        "modal",
        {
            "App": _DummyModalApp,
            "Function": _DummyModalFunction,
            "Image": _DummyModalImage,
            "Volume": _DummyModalVolume,
        },
    )

    _add_stub("tqdm", {"tqdm": lambda it, **kwargs: it})
    _add_stub(
        "torch",
        {
            "cuda": SimpleNamespace(is_available=lambda: False),
            "nn": types.ModuleType("torch.nn"),
            "no_grad": MagicMock(),
        },
    )
    _add_stub("python_speech_features", {"mfcc": MagicMock()})
    _add_stub("cv2", {
        "VideoWriter": MagicMock(),
        "VideoWriter_fourcc": MagicMock(return_value=0),
        "imread": MagicMock(),
        "resize": MagicMock(),
        "rectangle": MagicMock(),
        "putText": MagicMock(),
        "FONT_HERSHEY_SIMPLEX": 0,
    })

    # Minimal numpy-like stub if numpy is not installed
    _add_stub(
        "numpy",
        {
            "pad": lambda arr, *a, **kw: arr,
            "mean": lambda vals, *a, **kw: sum(vals) / len(vals) if vals else 0.0,
            "array": lambda x: x,
        },
    )

    _add_stub("scipy", {})
    _add_stub("scipy.signal", {"medfilt": lambda x, kernel_size=13: list(x)})
    _add_stub("scipy.io", {})
    _add_stub("scipy.io.wavfile", {"read": MagicMock(return_value=(16000, []))})
    _add_stub("scipy.interpolate", {"interp1d": MagicMock()})
    if "scipy" in stubs:
        sys.modules["scipy"].signal = sys.modules["scipy.signal"]
        sys.modules["scipy"].io = sys.modules["scipy.io"]
        sys.modules["scipy.io"].wavfile = sys.modules["scipy.io.wavfile"]
        sys.modules["scipy"].interpolate = sys.modules["scipy.interpolate"]

    _add_stub("sklearn", {})
    _add_stub(
        "sklearn.metrics",
        {"accuracy_score": MagicMock(), "f1_score": MagicMock()},
    )
    if "sklearn" in stubs:
        sys.modules["sklearn"].metrics = sys.modules["sklearn.metrics"]

    # Stub internal heavy model modules only if torch/cv2 had to be stubbed
    if "torch" in stubs or "cv2" in stubs:
        _add_stub(
            "podreel_asd.asd_core.model.faceDetector.s3fd",
            {"S3FD": MagicMock()},
        )
        _add_stub("podreel_asd.asd_core.ASD", {"ASD": MagicMock()})


async def _asgi_post_json(app: FastAPI, path: str, payload: dict) -> tuple[int, dict]:
    """Send an HTTP POST JSON request directly to a FastAPI ASGI app."""
    body = json.dumps(payload).encode("utf-8")
    sent = False
    status_code = 0
    response_chunks: list[bytes] = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    await app(scope, receive, send)
    raw = b"".join(response_chunks).decode("utf-8")
    return status_code, json.loads(raw) if raw else {}


class TestClipIdValidation(unittest.TestCase):
    VALID_IDS = [
        "550e8400-e29b-41d4-a716-446655440000",
        "clip_123",
        "Clip-ABC_09",
        "a",
        "_leading_underscore",
        "a" * 128,
    ]

    INVALID_IDS = [
        "",
        "a" * 129,
        "-leading-hyphen",
        "--flag",
        "clip 123",
        "clip;id",
        "clip; touch /tmp/pwned",
        'clip"quote',
        "clip'quote",
        "../etc/passwd",
        "dir/clip",
        "dir\\clip",
        "clip.mp4",
        "..",
        "$(whoami)",
        "`id`",
        "clip|cat",
        "clip&id",
        "clip*",
        "clip?",
        "valid_id\n",
    ]

    def test_validate_clip_id_accepts_valid_ids(self):
        for clip_id in self.VALID_IDS:
            with self.subTest(clip_id=clip_id):
                self.assertEqual(validate_clip_id(clip_id), clip_id)

    def test_validate_clip_id_rejects_invalid_ids(self):
        for clip_id in self.INVALID_IDS:
            with self.subTest(clip_id=clip_id):
                with self.assertRaises(ValueError):
                    validate_clip_id(clip_id)

    def test_detect_request_model_validation(self):
        for clip_id in self.VALID_IDS:
            req = DetectRequest(
                clip_url="https://example.com/clip.mp4",
                clip_id=clip_id,
                clip_ext="mp4",
                start=0,
                end=1000,
            )
            self.assertEqual(req.clip_id, clip_id)

        for clip_id in self.INVALID_IDS:
            with self.subTest(clip_id=clip_id):
                with self.assertRaises(ValidationError):
                    DetectRequest(
                        clip_url="https://example.com/clip.mp4",
                        clip_id=clip_id,
                        clip_ext="mp4",
                        start=0,
                        end=1000,
                    )


class TestDetectActiveFacesEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_stub_modules()
        cls.detect_module = importlib.import_module("podreel_asd.routes.detect")
        cls.app = FastAPI()
        cls.app.include_router(cls.detect_module.router)

    def test_post_detect_active_faces_returns_422_for_invalid_clip_ids(self):
        invalid_ids = [
            "",
            "-leading-hyphen",
            "clip with spaces",
            "clip;rm -rf /",
            'clip"quoted"',
            "clip'quoted'",
            "../traversal",
            "nested/path",
            "nested\\path",
            "clip.mp4",
            "clip\n",
        ]
        for clip_id in invalid_ids:
            with self.subTest(clip_id=clip_id):
                status, _ = asyncio.run(
                    _asgi_post_json(
                        self.app,
                        "/detect-active-faces",
                        {
                            "clip_url": "https://example.com/video.mp4",
                            "clip_id": clip_id,
                            "clip_ext": "mp4",
                            "start": 0,
                            "end": 5000,
                        },
                    )
                )
                self.assertEqual(status, 422)

    def test_post_detect_active_faces_accepts_valid_clip_ids(self):
        valid_ids = [
            "550e8400-e29b-41d4-a716-446655440000",
            "clip_abc123",
            "Clip-99",
        ]
        with patch.object(self.detect_module, "process_clip") as mock_process:
            for clip_id in valid_ids:
                with self.subTest(clip_id=clip_id):
                    status, body = asyncio.run(
                        _asgi_post_json(
                            self.app,
                            "/detect-active-faces",
                            {
                                "clip_url": "https://example.com/video.mp4",
                                "clip_id": clip_id,
                                "clip_ext": "mp4",
                                "start": 0,
                                "end": 5000,
                            },
                        )
                    )
                    self.assertEqual(status, 200)
                    self.assertIn("job_id", body)
            self.assertEqual(mock_process.call_count, len(valid_ids))


class TestModalAndPipelineSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_stub_modules()
        cls.modal_app = importlib.import_module("modal_app")
        cls.pipeline = importlib.import_module(
            "podreel_asd.asd_core.columbia_pipeline"
        )

    def test_run_pipeline_gpu_rejects_invalid_clip_id(self):
        for bad_id in ["", "../escape", "a;id", "-flag", "clip 1"]:
            with self.subTest(clip_id=bad_id):
                with patch("tempfile.mkdtemp") as mock_mkdtemp:
                    with self.assertRaises(ValueError):
                        self.modal_app.run_pipeline_gpu(bad_id, b"fake-bytes")
                    mock_mkdtemp.assert_not_called()

    def test_run_pipeline_rejects_invalid_video_name(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for bad_name in ["*", "clip?", "../evil", "a;id", "-flag", ""]:
                with self.subTest(video_name=bad_name):
                    with self.assertRaises(ValueError):
                        self.pipeline.run_pipeline(bad_name, tmpdir, os.path.join(tmpdir, "out"))

    def test_resolve_video_path_exact_lookup_no_globbing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "clip_123.mp4"
            mp4.write_bytes(b"mp4")
            avi = Path(tmpdir) / "clip_avi.avi"
            avi.write_bytes(b"avi")
            dotted = Path(tmpdir) / "clip_123.extra.mp4"
            dotted.write_bytes(b"extra")

            self.assertEqual(
                self.pipeline._resolve_video_path(tmpdir, "clip_123"),
                str(mp4),
            )
            self.assertEqual(
                self.pipeline._resolve_video_path(tmpdir, "clip_avi"),
                str(avi),
            )
            with self.assertRaises(FileNotFoundError):
                self.pipeline._resolve_video_path(tmpdir, "*")
            with self.assertRaises(FileNotFoundError):
                self.pipeline._resolve_video_path(tmpdir, "missing_clip")

    def test_run_pipeline_uses_subprocess_run_list_args_without_shell(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            clip_id = "550e8400-e29b-41d4-a716-446655440000"
            video_file = Path(tmpdir) / f"{clip_id}.mp4"
            video_file.write_bytes(b"dummy")
            out_dir = os.path.join(tmpdir, "out")

            with (
                patch.object(self.pipeline.subprocess, "run") as mock_run,
                patch.object(self.pipeline.subprocess, "call") as mock_call,
                patch.object(self.pipeline, "inference_video", return_value=[]),
                patch.object(self.pipeline, "evaluate_network", return_value=[]),
                patch.object(self.pipeline, "visualization"),
            ):
                self.pipeline.run_pipeline(clip_id, tmpdir, out_dir)

            mock_call.assert_not_called()
            self.assertEqual(mock_run.call_count, 3)
            for call_args in mock_run.call_args_list:
                cmd = call_args.args[0]
                kwargs = call_args.kwargs
                self.assertIsInstance(cmd, list)
                self.assertEqual(cmd[0], "ffmpeg")
                self.assertFalse(kwargs.get("shell", False))
                self.assertTrue(kwargs.get("check", False))

    def test_run_pipeline_propagates_ffmpeg_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            clip_id = "clip_fail_01"
            (Path(tmpdir) / f"{clip_id}.mp4").write_bytes(b"dummy")
            out_dir = os.path.join(tmpdir, "out")

            with patch.object(
                self.pipeline.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(1, ["ffmpeg"]),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    self.pipeline.run_pipeline(clip_id, tmpdir, out_dir)

    def test_crop_video_uses_subprocess_run_list_args_without_shell(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            frames_dir = Path(tmpdir) / "pyframes"
            frames_dir.mkdir()
            (frames_dir / "000001.jpg").write_bytes(b"img")

            crop_prefix = os.path.join(tmpdir, "00000")
            Path(f"{crop_prefix}t.avi").write_bytes(b"temp-video")

            args = SimpleNamespace(
                pyframesPath=str(frames_dir),
                cropScale=0.40,
                audioFilePath=os.path.join(tmpdir, "audio.wav"),
                nDataLoaderThread=4,
            )
            fake_frame = MagicMock()
            fake_frame.__getitem__.return_value = MagicMock()
            track = {
                "frame": [0],
                "bbox": [[10.0, 10.0, 50.0, 50.0]],
            }

            with (
                patch.object(self.pipeline.cv2, "VideoWriter", return_value=MagicMock()),
                patch.object(self.pipeline.cv2, "imread", return_value=fake_frame),
                patch.object(self.pipeline.cv2, "resize", return_value=fake_frame),
                patch.object(self.pipeline.numpy, "pad", return_value=fake_frame),
                patch.object(self.pipeline.signal, "medfilt", side_effect=lambda x, **kw: list(x)),
                patch.object(self.pipeline.wavfile, "read", return_value=(16000, [])),
                patch.object(self.pipeline.subprocess, "run") as mock_run,
                patch.object(self.pipeline.subprocess, "call") as mock_call,
            ):
                self.pipeline.crop_video(args, track, crop_prefix)

            mock_call.assert_not_called()
            self.assertEqual(mock_run.call_count, 2)
            for call_args in mock_run.call_args_list:
                cmd = call_args.args[0]
                kwargs = call_args.kwargs
                self.assertIsInstance(cmd, list)
                self.assertEqual(cmd[0], "ffmpeg")
                self.assertFalse(kwargs.get("shell", False))
                self.assertTrue(kwargs.get("check", False))

    def test_visualization_uses_subprocess_run_list_args_without_shell(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            frames_dir = Path(tmpdir) / "pyframes"
            frames_dir.mkdir()
            (frames_dir / "000001.jpg").write_bytes(b"img")
            pyavi_dir = Path(tmpdir) / "pyavi"
            pyavi_dir.mkdir()

            args = SimpleNamespace(
                pyframesPath=str(frames_dir),
                pyaviPath=str(pyavi_dir),
                nDataLoaderThread=4,
            )
            fake_img = SimpleNamespace(shape=(100, 200, 3))

            with (
                patch.object(self.pipeline.cv2, "imread", return_value=fake_img),
                patch.object(self.pipeline.cv2, "VideoWriter", return_value=MagicMock()),
                patch.object(self.pipeline.subprocess, "run") as mock_run,
                patch.object(self.pipeline.subprocess, "call") as mock_call,
            ):
                self.pipeline.visualization([], [], args)

            mock_call.assert_not_called()
            self.assertEqual(mock_run.call_count, 1)
            cmd = mock_run.call_args.args[0]
            kwargs = mock_run.call_args.kwargs
            self.assertIsInstance(cmd, list)
            self.assertEqual(cmd[0], "ffmpeg")
            self.assertFalse(kwargs.get("shell", False))
            self.assertTrue(kwargs.get("check", False))


if __name__ == "__main__":
    unittest.main()
