# syntax=docker/dockerfile:1
#
# Tsumugi V2 piano cover GPU image for the suanli.cn (gongji) 4090 deployment.
# Built on GitHub Actions (linux/amd64) — no GPU or model downloads at deploy time.
#
# Contents: Python 3.12 + ffmpeg + fluidsynth, pinned torch 2.11.0+cu128
# (wheel ships its own CUDA 12.8 runtime), locked tsumugi deps, the three
# source checkouts, and every model weight (~5.2 GB).
#
# Run: TSUMUGI_API_TOKEN=<43-128 url-safe chars> PORT=8100 python /app/run_server.py

# ACR GitHub 构建机能拉公共 docker.io 镜像；共绩私有 harbor 拉不到，换官方 python
FROM docker.io/library/python:3.12-ubuntu22.04

ARG PIANO_COMMIT=36f50c1d76ac36b11c7c9de701d231649ba17680
ARG PIANO_TAR_SHA256=67e8139ced8cfac0ca92e936465a9b334de43b5a483ed04f6cae8bc92a7a9ad6
ARG TSUMUGI_COMMIT=f97690a37ee22d6bad0074bd0723cf6587758002
ARG TSUMUGI_TAR_SHA256=4fd95d3ff8fe64cf665bcf413b99a90a308bb5dceacaaf145e9cc58eb62f825c
ARG SHEETSAGE_COMMIT=edb9e7562be134aac92d1eadf5bfe868453d9386
ARG SOUNDFONT_SHA256=ee51d2c4b1525e70f19a45909c4fd7a2e26d91d115fa89dbf5a6bc413d8b9bf3

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TSUMUGI_DATA_ROOT=/app \
    PORT=8100 \
    HF_HUB_OFFLINE=1

# 1. Pre-warm BuildKit cache by running the base image layer first
#    (this layer is cached across runs, so subsequent builds skip it)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential ca-certificates curl ffmpeg fluidsynth libsndfile1 pkg-config util-linux \
    && rm -rf /var/lib/apt/lists/*

# --- Source checkouts (git archive tarballs, checksum-verified) ---------------------
RUN set -eux; \
    curl -fsSL --retry 3 -o /tmp/cover.tgz \
      "https://github.com/anime-song/tsumugi-piano-cover/archive/${PIANO_COMMIT}.tar.gz"; \
    echo "${PIANO_TAR_SHA256}  /tmp/cover.tgz" | sha256sum -c -; \
    mkdir -p /app/source/tsumugi-piano-cover; \
    tar -xzf /tmp/cover.tgz --strip-components=1 -C /app/source/tsumugi-piano-cover; \
    printf '%s\n' "${PIANO_COMMIT}" > /app/source/tsumugi-piano-cover/.source-commit; \
    rm -f /tmp/cover.tgz; \
    curl -fsSL --retry 3 -o /tmp/tsumugi.tgz \
      "https://github.com/anime-song/tsumugi/archive/${TSUMUGI_COMMIT}.tar.gz"; \
    echo "${TSUMUGI_TAR_SHA256}  /tmp/tsumugi.tgz" | sha256sum -c -; \
    mkdir -p /app/source/tsumugi; \
    tar -xzf /tmp/tsumugi.tgz --strip-components=1 -C /app/source/tsumugi; \
    printf '%s\n' "${TSUMUGI_COMMIT}" > /app/source/tsumugi/.source-commit; \
    rm -f /tmp/tsumugi.tgz

# --- SheetSage2-Refined source checkout (referenced as a local file: dep) -----------
RUN set -eux; \
    curl -fsSL --retry 3 -o /tmp/sheetsage.tgz \
      "https://github.com/anime-song/SheetSage2-Refined/archive/${SHEETSAGE_COMMIT}.tar.gz"; \
    mkdir -p /app/source/sheetsage-refined; \
    tar -xzf /tmp/sheetsage.tgz --strip-components=1 -C /app/source/sheetsage-refined; \
    printf '%s\n' "${SHEETSAGE_COMMIT}" > /app/source/sheetsage-refined/.source-commit; \
    rm -f /tmp/sheetsage.tgz

# --- Python environment: locked tsumugi deps + pinned cu128 torch -------------------
# The cu128 wheels bundle their own CUDA 12.8 runtimes, so no separate toolkit
# installation is required.
RUN set -eux; \
    python -m pip install --no-cache-dir --upgrade 'setuptools<82' wheel uv; \
    cd /app/source/tsumugi; \
    uv export --frozen --no-dev --extra stem --extra sheetsage \
      --no-emit-project --no-hashes --no-annotate --no-header --output-file /tmp/requirements-amt.lock; \
    python - /app/source/tsumugi-piano-cover/requirements.txt /tmp/requirements-amt.lock \
      /app/requirements-gpu.txt "${SHEETSAGE_COMMIT}" /app/source/sheetsage-refined <<'PY'
import re
import sys
from pathlib import Path

cover, amt, target, commit, sheetsage_dir = map(str, sys.argv[1:])
cover_lines = Path(cover).read_text(encoding="utf-8").splitlines()
amt_lines = Path(amt).read_text(encoding="utf-8").splitlines()
sheet = f"sheetsage2-refined @ git+https://github.com/anime-song/SheetSage2-Refined@{commit}"
if sheet not in amt_lines:
    raise SystemExit("Unexpected SheetSage requirement in the upstream lock")

# Select the platform's supported torch build. Its wheel supplies its own CUDA dependencies.
cuda_packages = re.compile(r"^(torch|torchaudio|cuda-[\w-]+|nvidia-[\w-]+|triton(?:-windows)?)==")
lines = [
    "--extra-index-url https://mirror.nju.edu.cn/pytorch/whl/cu128",
    "--extra-index-url https://download.pytorch.org/whl/cu128",
    "torch==2.11.0+cu128",
    "torchaudio==2.11.0+cu128",
]
for line in amt_lines:
    if cuda_packages.match(line) or line.startswith("setuptools=="):
        continue
    if line == sheet:
        lines.append(f"sheetsage2-refined @ file://{sheetsage_dir}")
    else:
        lines.append(line)
lines += [line for line in cover_lines if not line.startswith(
    ("--extra-index-url", "torch==", "triton-windows", "sheetsage2-refined"))]
Path(target).write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
RUN uv pip install --python "$(which python)" --no-cache \
      --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
      --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
      --index-strategy unsafe-best-match \
      -r /app/requirements-gpu.txt

# Fix httpx2/zlib compatibility (httpx2's gzip decoder passes keyword args
# to zlib.decompressobj.process() which older zlib versions reject).
# Upgrade huggingface_hub to the latest which bundles a compatible httpx2.
RUN uv pip install --python "$(which python)" --no-cache \
      --index-url https://pypi.org/simple/ \
      --upgrade huggingface_hub

# --- Model weights (pinned revisions, downloaded via curl to avoid httpx2 bug) ------
# GitHub Actions runs on overseas (US/EU) runners — use huggingface.co directly.
# huggingface_hub 2.x has an httpx2/zlib bug on Python 3.12, so download via curl.
# Download all 4 repos in parallel to reduce total download time.
COPY deploy/tsumugi-gongji/download_models.sh /tmp/download_models.sh
RUN set -eux; \
    export HF_ENDPOINT=https://huggingface.co; \
    mkdir -p /app/models /app/source/tsumugi/checkpoints/soundfonts /app/cache/stem-splitter; \
    bash /tmp/download_models.sh; \
    rm /tmp/download_models.sh

# --- Soundfont + checkpoint symlinks -------------------------------------------------
RUN set -eux; \
    soundfont=/app/source/tsumugi/checkpoints/soundfonts/MuseScore_General.sf2; \
    curl -fsSL --retry 3 --max-time 900 \
      "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2" \
      -o "$soundfont.part"; \
    echo "${SOUNDFONT_SHA256}  $soundfont.part" | sha256sum -c -; \
    mv "$soundfont.part" "$soundfont"; \
    for file in /app/models/amt/*.pth; do ln -sfn "$(realpath "$file")" "/app/source/tsumugi/checkpoints/$(basename "$file")"; done; \
    ln -sfn "$(realpath /app/models/stem/stem_splitter.pt)" /app/source/tsumugi/checkpoints/stem_splitter.pt; \
    ln -sfn "$(realpath /app/models/stem/stem_splitter.pt)" /app/cache/stem-splitter/stem_splitter.pt; \
    ln -sfn "$(realpath /app/models/sheetsage)" /app/source/tsumugi/anime-song/SheetSage2-Refined

# --- Import sanity check (CPU-side; CUDA is asserted at runtime, not build time) ----
RUN python -c "import fastapi, symusic, torch, uvicorn; print(torch.__version__, torch.version.cuda)" \
    && python -c "import librosa, pretty_midi, soundfile, stem_splitter, torch, torchaudio; print('deps ok')"

# --- Server entry point ---------------------------------------------------------------
COPY deploy/tsumugi-gongji/run_server.py /app/run_server.py
ENV HF_HUB_OFFLINE=1 \
    STEM_SPLITTER_CACHE=/app/cache/stem-splitter \
    TSUMUGI_SOUNDFONT_PATH=/app/source/tsumugi/checkpoints/soundfonts/MuseScore_General.sf2 \
    TSUMUGI_FLUIDSYNTH_PATH=/usr/bin/fluidsynth \
    TSUMUGI_DATA_ROOT=/app

EXPOSE 9000
# FC 用 $CAPort 注入实际端口（默认 9000）；run_server.py 读 PORT 环境变量
ENV PORT=9000
CMD ["python", "/app/run_server.py"]
