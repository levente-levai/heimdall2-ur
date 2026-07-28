#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./build-showcase.sh [--help]

Build the heimdall-showcase Docker image and stage a ready-to-launch bundle in
.deployment/. Run this before ./launch-showcase.sh.

Examples:
  ./build-showcase.sh              # build image + stage .deployment/
  ./launch-showcase.sh             # run it (foreground)
  ./launch-showcase.sh --detach    # run detached

Before field use:
  1. cp showcase.env.example showcase.env
  2. Fill in HEIMDALL_SHOWCASE_CAMERA_PASSWORD.
  3. Pre-provision models in HEIMDALL_SHOWCASE_HOST_MODELS_DIR for offline use.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

if [[ $# -gt 0 ]]; then
  usage >&2
  exit 2
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker not found in PATH." >&2
  exit 1
fi

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
env_file="${root_dir}/showcase.env"
deploy_dir="${root_dir}/.deployment"
image_tag="heimdall-showcase:local"

if [[ ! -f "${env_file}" ]]; then
  echo "ERROR: copy \`showcase.env.example\` -> \`showcase.env\` and fill in the camera password." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
. "${env_file}"
set +a

data_dir="${HEIMDALL_SHOWCASE_DATA_DIR:-/data/experiments}"
host_models_dir="${HEIMDALL_SHOWCASE_HOST_MODELS_DIR:-/data/heimdall-models}"

mkdir -p \
  "${data_dir}" \
  "${host_models_dir}/.cache/fast-plate-ocr" \
  "${host_models_dir}/.cache/open-image-models" \
  "${host_models_dir}/torch" \
  "${host_models_dir}/ultralytics"

docker build -t "${image_tag}" "${root_dir}"

rm -rf "${deploy_dir}"
mkdir -p "${deploy_dir}"
cp "${env_file}" "${deploy_dir}/showcase.env"

cat > "${deploy_dir}/docker-compose.yml" <<EOF
services:
  heimdall-showcase:
    image: ${image_tag}
    network_mode: host
    env_file:
      - showcase.env
    environment:
      HOME: /models
      HEIMDALL_SHOWCASE_MODELS_DIR: /models
      TORCH_HOME: /models/torch
      YOLO_CONFIG_DIR: /models/ultralytics
      XDG_CACHE_HOME: /models/.cache
    volumes:
      - ${data_dir}:${data_dir}
      - ${host_models_dir}:/models
EOF

{
  echo "built_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit=$(git -C "${root_dir}" rev-parse --short HEAD)"
  echo "image_tag=${image_tag}"
  echo "data_dir=${data_dir}"
  echo "host_models_dir=${host_models_dir}"
} > "${deploy_dir}/build-info.txt"

echo "Built ${image_tag} and staged ${deploy_dir}/"
echo "Now run ./launch-showcase.sh"
