#!/bin/bash
set -e
umask 077

# huggingface.co CDN drops ~2.8GB files mid-transfer from GitHub US runners
# ("curl: (23) Failure writing output to destination"). Try huggingface.co
# first, fall back to hf-mirror.com with resume support.

HF_PRIMARY="https://huggingface.co"
HF_FALLBACK="https://hf-mirror.com"

DOWNLOAD_FILE() {
  # $1=repo $2=revision $3=file $4=out_path
  local repo="$1" revision="$2" file="$3" out_path="$4"
  local url
  for url in \
    "${HF_PRIMARY}/${repo}/resolve/${revision}/${file}" \
    "${HF_FALLBACK}/${repo}/resolve/${revision}/${file}"; do
    for attempt in 1 2 3; do
      # -C - resumes from where a partial download left off
      if curl -fSL --retry 1 --retry-delay 2 --max-time 600 \
          -C - "$url" -o "$out_path" 2>/dev/null; then
        return 0
      fi
      sleep 2
    done
  done
  echo "ERROR: failed to download ${repo}/${file} from all endpoints" >&2
  return 1
}

DOWNLOAD_REPO() {
  local repo="$1" revision="$2" out_dir="$3"
  local out_path
  mkdir -p "$out_dir"
  local files
  files=$(curl -fsSL "${HF_FALLBACK}/api/models/${repo}/revision/${revision}" | \
    python3 -c "import json,sys; d=json.load(sys.stdin); [print(f['rfilename']) for f in d.get('siblings',[])]")
  local file_count=0
  for file in $files; do
    out_path="${out_dir}/${file}"
    mkdir -p "$(dirname "$out_path")"
    echo "Downloading ${repo}/${file}"
    DOWNLOAD_FILE "$repo" "$revision" "$file" "$out_path"
    local size
    size=$(wc -c < "$out_path" 2>/dev/null || echo 0)
    if [ "$size" -eq 0 ]; then
      echo "ERROR: ${out_path} is empty" >&2
      exit 1
    fi
    echo "  ${file}: ${size} bytes"
    file_count=$((file_count + 1))
  done
  echo "Completed ${repo} (${file_count} files)"
}

mkdir -p /app/models /app/source/tsumugi/checkpoints/soundfonts /app/cache/stem-splitter

DOWNLOAD_REPO "anime-song/instrument_agnostic_amt" "c6ee8a22626cd7185031ee71ce7cea27ec862781" "/app/models/amt"
DOWNLOAD_REPO "anime-song/tsumugi-piano-cover-v2" "bd9ad18e8ce6fa0c4f2f7c29715a039359e19db0" "/app/models/cover-v2"
DOWNLOAD_REPO "anime-song/SheetSage2-Refined" "5e9c494941b8c0bb322d9f17f365a6f886d5e562" "/app/models/sheetsage"
DOWNLOAD_REPO "anime-song/stem-splitter" "8cf8a201016f76a23db793f4781e436d2bd450b6" "/app/models/stem"

echo "All model downloads complete"
