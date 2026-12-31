import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
from pathlib import Path
import socket
import threading
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest

from podreel_asd import config
from podreel_asd.main import app
from podreel_asd.models import DetectRequest
from podreel_asd.routes import detect


def _fake_getaddrinfo(ips: list[str]):
    def _resolver(host, port, *args, **kwargs):
        results = []
        for ip in ips:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sockaddr = (ip, port or 443, 0, 0) if family == socket.AF_INET6 else (ip, port or 443)
            results.append((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr))
        return results

    return _resolver


@pytest.fixture(autouse=True)
def _clean_env_and_jobs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ALLOWED_CLIP_URL_HOSTS", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("ALLOW_INSECURE_CLIP_URL", raising=False)
    detect.jobs.clear()
    yield
    detect.jobs.clear()


class TestValidateClipUrl:
    def test_accepts_valid_https_allowlisted_host(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10"]))

        url = "https://bucket.s3.eu-north-1.amazonaws.com/episodes/clip.mp4?X-Amz-Signature=abc"
        assert config.validate_clip_url(url) == url

    def test_accepts_wildcard_subdomain_allowlist(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "*.r2.cloudflarestorage.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["104.18.2.1"]))

        url = "https://acct123.r2.cloudflarestorage.com/podreel/clip.mp4"
        assert config.validate_clip_url(url) == url

        with pytest.raises(ValueError, match="not allowed"):
            config.validate_clip_url("https://evilr2.cloudflarestorage.com/clip.mp4")

        with pytest.raises(ValueError, match="not allowed"):
            config.validate_clip_url("https://r2.cloudflarestorage.com/clip.mp4")

    def test_rejects_when_allowlist_unset_or_wildcard_only(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10"]))

        with pytest.raises(ValueError, match="not allowed"):
            config.validate_clip_url("https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4")

        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "*, *., .")
        with pytest.raises(ValueError, match="not allowed"):
            config.validate_clip_url("https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4")

    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
            "file:///etc/passwd",
            "ftp://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
            "data:text/plain;base64,SGVsbG8=",
            "https://user:pass@bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
            "https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4\n",
            "",
        ],
    )
    def test_rejects_invalid_schemes_and_malformed_urls(
        self, monkeypatch: pytest.MonkeyPatch, bad_url: str
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        with pytest.raises(ValueError):
            config.validate_clip_url(bad_url)

    @pytest.mark.parametrize(
        "blocked_ip",
        [
            "127.0.0.1",
            "169.254.169.254",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "224.0.0.1",
            "240.0.0.1",
            "0.0.0.0",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
        ],
    )
    def test_rejects_non_public_resolved_ips(
        self, monkeypatch: pytest.MonkeyPatch, blocked_ip: str
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo([blocked_ip]))

        with pytest.raises(ValueError, match="public IP"):
            config.validate_clip_url("https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4")

    def test_rejects_mixed_public_and_private_dns_results(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10", "10.0.0.5"]))

        with pytest.raises(ValueError, match="public IP"):
            config.validate_clip_url("https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4")

    def test_insecure_dev_opt_in_only_works_outside_production(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "minio,127.0.0.1")
        monkeypatch.setenv("ALLOW_INSECURE_CLIP_URL", "true")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["127.0.0.1"]))

        # Default ENVIRONMENT is production: must still reject http:// and loopback.
        with pytest.raises(ValueError):
            config.validate_clip_url("http://127.0.0.1:9000/podreel/clip.mp4")

        monkeypatch.setenv("ENVIRONMENT", "production")
        with pytest.raises(ValueError):
            config.validate_clip_url("http://127.0.0.1:9000/podreel/clip.mp4")

        # In development, allowlisted local http:// is permitted, but non-allowlisted hosts stay blocked.
        monkeypatch.setenv("ENVIRONMENT", "development")
        assert (
            config.validate_clip_url("http://127.0.0.1:9000/podreel/clip.mp4")
            == "http://127.0.0.1:9000/podreel/clip.mp4"
        )
        with pytest.raises(ValueError, match="not allowed"):
            config.validate_clip_url("http://169.254.169.254/latest/meta-data/")


class TestDownloadAndFfmpegSecurity:
    def test_download_rejects_redirect_to_private_ip(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10"]))

        requested_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requested_urls.append(str(request.url))
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )

        transport = httpx.MockTransport(handler)
        orig_async_client = httpx.AsyncClient

        def _client_factory(*args, **kwargs):
            kwargs["transport"] = transport
            return orig_async_client(*args, **kwargs)

        monkeypatch.setattr(detect.httpx, "AsyncClient", _client_factory)

        dest = tmp_path / "clip.mp4"
        with pytest.raises(ValueError):
            asyncio.run(
                detect._download_clip(
                    "https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
                    dest,
                )
            )

        assert requested_urls == ["https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4"]
        assert not dest.exists()

    def test_download_rejects_redirect_to_non_allowlisted_host(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10"]))

        requested_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requested_urls.append(str(request.url))
            return httpx.Response(
                302,
                headers={"Location": "https://evil.example.com/payload.mp4"},
            )

        transport = httpx.MockTransport(handler)
        orig_async_client = httpx.AsyncClient

        def _client_factory(*args, **kwargs):
            kwargs["transport"] = transport
            return orig_async_client(*args, **kwargs)

        monkeypatch.setattr(detect.httpx, "AsyncClient", _client_factory)

        dest = tmp_path / "clip.mp4"
        with pytest.raises(ValueError, match="not allowed"):
            asyncio.run(
                detect._download_clip(
                    "https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
                    dest,
                )
            )

        assert requested_urls == ["https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4"]
        assert not dest.exists()

    def test_download_follows_valid_redirect_between_allowlisted_hosts(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        monkeypatch.setenv(
            "ALLOWED_CLIP_URL_HOSTS",
            "bucket.s3.eu-north-1.amazonaws.com,cdn.s3.eu-north-1.amazonaws.com",
        )
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10"]))

        requested_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requested_urls.append(str(request.url))
            if request.url.host == "bucket.s3.eu-north-1.amazonaws.com":
                return httpx.Response(
                    302,
                    headers={"Location": "https://cdn.s3.eu-north-1.amazonaws.com/final.mp4"},
                )
            return httpx.Response(200, content=b"valid-video-payload")

        transport = httpx.MockTransport(handler)
        orig_async_client = httpx.AsyncClient

        def _client_factory(*args, **kwargs):
            kwargs["transport"] = transport
            return orig_async_client(*args, **kwargs)

        monkeypatch.setattr(detect.httpx, "AsyncClient", _client_factory)

        dest = tmp_path / "clip.mp4"
        asyncio.run(
            detect._download_clip(
                "https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
                dest,
            )
        )

        assert requested_urls == [
            "https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
            "https://cdn.s3.eu-north-1.amazonaws.com/final.mp4",
        ]
        assert dest.read_bytes() == b"valid-video-payload"

    def test_process_clip_uses_protocol_whitelist_and_sanitizes_ffmpeg_stderr(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10"]))

        async def _fake_download(clip_url: str, dest_path: Path, max_redirects: int = 5):
            dest_path.write_bytes(b"fake-video-bytes")

        monkeypatch.setattr(detect, "_download_clip", _fake_download)

        captured_cmd: list[str] = []
        secret_stderr = b"ffmpeg internal error: /var/secrets/key.pem Permission denied"

        class _FakeProc:
            returncode = 1

            async def communicate(self):
                return b"", secret_stderr

        async def _fake_create_subprocess_exec(*args, **kwargs):
            captured_cmd.extend(str(a) for a in args)
            return _FakeProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create_subprocess_exec)

        req = DetectRequest(
            clip_url="https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
            clip_id="job-test-1",
            clip_ext="mp4",
            start=0,
            end=1000,
        )
        job_id = "test-job-sanitized"
        detect.jobs[job_id] = detect.Job(status=detect.JobStatus.pending)

        with caplog.at_level(logging.ERROR, logger="podreel_asd.routes.detect"):
            asyncio.run(detect.process_clip(job_id, req))

        # Verify ffmpeg command restricts protocols to local file and never receives the remote URL.
        assert captured_cmd[0] == "ffmpeg"
        pw_idx = captured_cmd.index("-protocol_whitelist")
        i_idx = captured_cmd.index("-i")
        assert captured_cmd[pw_idx + 1] == "file"
        assert pw_idx < i_idx
        assert captured_cmd[i_idx + 1] != req.clip_url
        assert captured_cmd[i_idx + 1].endswith("source.mp4")

        # Verify GET /jobs/{job_id} returns a generic error without raw stderr.
        client = TestClient(app)
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "failed"
        assert body["error"] == "clip preprocessing failed"
        assert "/var/secrets/key.pem" not in body["error"]
        assert "Permission denied" not in body["error"]

        # Verify raw stderr was logged server-side.
        assert "/var/secrets/key.pem" in caplog.text


class TestDetectEndpointSSRFProtection:
    def test_loopback_ssrf_proof_rejected_with_zero_requests(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")

        received_requests: list[str] = []

        class _RecorderHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                received_requests.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"loopback-hit")

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _RecorderHandler)
        listener_port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            client = TestClient(app)
            payload = {
                "clip_url": f"http://127.0.0.1:{listener_port}/loopback-check-marker",
                "clip_id": "verify-ssrf-marker",
                "clip_ext": "mp4",
                "start": 0,
                "end": 1000,
            }
            resp = client.post("/detect-active-faces", json=payload)
            assert 400 <= resp.status_code < 500
            assert received_requests == []
            assert detect.jobs == {}
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_file_scheme_rejected_on_endpoint(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        client = TestClient(app)
        resp = client.post(
            "/detect-active-faces",
            json={
                "clip_url": "file:///etc/passwd",
                "clip_id": "file-read-attempt",
                "clip_ext": "mp4",
                "start": 0,
                "end": 1000,
            },
        )
        assert resp.status_code == 422
        assert detect.jobs == {}

    def test_allowlisted_host_resolving_to_loopback_rejected_on_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["127.0.0.1"]))

        client = TestClient(app)
        resp = client.post(
            "/detect-active-faces",
            json={
                "clip_url": "https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
                "clip_id": "dns-rebinding-check",
                "clip_ext": "mp4",
                "start": 0,
                "end": 1000,
            },
        )
        assert resp.status_code == 400
        assert detect.jobs == {}

    def test_valid_https_allowlisted_url_accepted_on_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("ALLOWED_CLIP_URL_HOSTS", "bucket.s3.eu-north-1.amazonaws.com")
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["52.95.169.10"]))
        mock_process = AsyncMock()
        monkeypatch.setattr(detect, "process_clip", mock_process)

        client = TestClient(app)
        resp = client.post(
            "/detect-active-faces",
            json={
                "clip_url": "https://bucket.s3.eu-north-1.amazonaws.com/clip.mp4",
                "clip_id": "valid-clip",
                "clip_ext": "mp4",
                "start": 0,
                "end": 1000,
            },
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert job_id in detect.jobs
        mock_process.assert_awaited_once()
