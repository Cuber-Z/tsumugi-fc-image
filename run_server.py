from __future__ import annotations

import hmac
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import torch


def data_root() -> Path:
    value = os.environ.get("TSUMUGI_DATA_ROOT", "/data/tsumugi")
    if not value.startswith("/") or value == "/":
        raise RuntimeError("TSUMUGI_DATA_ROOT must be an absolute non-root path")
    return Path(value).resolve()


def require_token() -> str:
    token = os.environ.get("TSUMUGI_API_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", token):
        raise RuntimeError("TSUMUGI_API_TOKEN must be 43-128 URL-safe characters")
    return token


class BearerAuthMiddleware:
    def __init__(self, app, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode("ascii")

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope.get("path") not in {"/api/config", "/ready", "/live"}:
            headers = dict(scope.get("headers", []))
            supplied = headers.get(b"authorization", b"")
            if not hmac.compare_digest(supplied, self.expected):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"www-authenticate", b"Bearer"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": b'{"detail":"unauthorized"}'})
                return
        await self.app(scope, receive, send)


def install_load_waveform_fallback() -> None:
    try:
        import numpy as np
        import sheetsage2_refined.beats as _ss_beats
        import sheetsage2_refined.transcribe as _ss_transcribe
    except ImportError:
        return

    orig_load_waveform = _ss_transcribe.load_waveform

    def load_waveform_with_ffmpeg_fallback(path: Path, sample_rate: int = 24_000) -> torch.Tensor:
        try:
            return orig_load_waveform(path, sample_rate)
        except Exception:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=120,
            )
            samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            if samples.size == 0:
                raise RuntimeError(f"Decoded empty audio from {path.name}")
            return torch.from_numpy(samples)

    _ss_transcribe.load_waveform = load_waveform_with_ffmpeg_fallback
    _ss_beats.load_waveform = load_waveform_with_ffmpeg_fallback


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    token = require_token()
    root = data_root()
    marker = root / ".bootstrap-cu128-v2-complete"
    if not marker.is_file():
        raise RuntimeError("Bootstrap is incomplete")

    source = root / "source" / "tsumugi-piano-cover"
    tsumugi_source = root / "source" / "tsumugi"
    models = root / "models"
    cover = models / "cover-v2"
    sys.path.insert(0, str(source))
    from cover_studio.app import API_VERSION, create_app
    from cover_studio.engine import Engine, ModelEntry, TsumugiSetup

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    required = [
        cover / "config.json",
        cover / "piano_ar" / "model.safetensors",
        cover / "piano_cover" / "model.safetensors",
        cover / "piano_cover" / "frames_pca.npz",
        cover / "piano_perf2score" / "model.safetensors",
        models / "sheetsage" / "config.json",
        tsumugi_source / "checkpoints" / "best_model.pth",
        tsumugi_source / "checkpoints" / "stem_splitter.pt",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing model artifacts: {', '.join(missing)}")

    model_entries = [
        ModelEntry(id="export:cover-v2", label="V2", kind="export", spec=str(cover)),
    ]
    score_entries = [
        ModelEntry(
            id="score:export:piano-perf2score",
            label="Piano performance to score",
            kind="export",
            spec=str(cover / "piano_perf2score"),
        ),
    ]
    tsumugi = TsumugiSetup.detect(tsumugi_source, Path(sys.executable), None)
    if tsumugi is None:
        raise RuntimeError("Tsumugi source was not found")
    tsumugi.device = "cuda"
    install_load_waveform_fallback()
    engine = Engine(
        model_entries,
        "cuda",
        tsumugi,
        str(models / "sheetsage"),
        cover / "piano_cover" / "frames_pca.npz",
        score_entries,
    )
    # Source uploads are transient even when models are mounted on a shared volume.
    from tempfile import mkdtemp

    project_root = Path(mkdtemp(prefix="tsumugi-projects-", dir="/tmp"))
    app = create_app(project_root, engine)
    upstream_route_count = len(app.router.routes)

    @app.get("/ready")
    def ready() -> dict:
        free, total = torch.cuda.mem_get_info()
        return {
            "status": "ready",
            "api_version": API_VERSION,
            "gpu": torch.cuda.get_device_name(0),
            "vram_free_gb": round(free / 1_000_000_000, 2),
            "vram_total_gb": round(total / 1_000_000_000, 2),
        }

    @app.get("/live")
    def live() -> dict:
        return {"status": "ok"}

    # Cover Studio ends with a GET catch-all. Health routes must match first.
    routes = app.router.routes
    routes[:] = routes[upstream_route_count:] + routes[:upstream_route_count]
    app.add_middleware(BearerAuthMiddleware, token=token)

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        # FC 注入 CAPort（默认 9000）；其次 PORT；最后 9000 兜底
        port = int(os.environ.get("CAPort") or os.environ.get("PORT") or "9000"),
        access_log=False,
        timeout_keep_alive=75,
    )


if __name__ == "__main__":
    main()
