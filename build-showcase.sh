#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./build-showcase.sh [--cached] [--help]

Build the heimdall-showcase Docker image and stage a ready-to-launch bundle in
.deployment/. Run this before ./launch-showcase.sh.

By default the image is rebuilt FROM SCRATCH (docker build --pull --no-cache),
so what you launch always matches the working tree. This takes several minutes
(torch/ultralytics on arm64) but removes any doubt about a stale layer shipping
to the field.

Options:
  --cached    Reuse Docker layer cache (fast, for local iteration only).
              Do NOT use for a field build.

Examples:
  ./build-showcase.sh              # full rebuild + stage .deployment/  (use this for the field)
  ./build-showcase.sh --cached     # fast rebuild while developing
  ./launch-showcase.sh             # run it (foreground)
  ./launch-showcase.sh --detach    # run detached

Before field use:
  1. cp showcase.env.example showcase.env
  2. Fill in HEIMDALL_SHOWCASE_CAMERA_PASSWORD.
  3. Pre-provision models in HEIMDALL_SHOWCASE_HOST_MODELS_DIR for offline use.
  4. Ensure the runtime user owns the data/model roots; this script refuses
     root-owned caches because the container runs as the build user.
EOF
}

use_cache=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help | -h)
      usage
      exit 0
      ;;
    --cached)
      use_cache=1
      shift
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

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
runtime_uid="$(id -u)"
runtime_gid="$(id -g)"

if [[ "${runtime_uid}" == "0" ]]; then
  echo "ERROR: run ./build-showcase.sh as the non-root field user, not root." >&2
  exit 1
fi

ownership_fix="sudo chown -R ${runtime_uid}:${runtime_gid} ${data_dir} ${host_models_dir}"

ensure_owned_writable() {
  local path="$1"
  local bad_path

  if [[ ! -w "${path}" ]]; then
    echo "ERROR: ${path} is not writable by runtime user ${runtime_uid}:${runtime_gid}." >&2
    echo "Run: ${ownership_fix}" >&2
    exit 1
  fi

  bad_path="$(find "${path}" \( ! -uid "${runtime_uid}" -o ! -gid "${runtime_gid}" \) -print -quit 2>/dev/null || true)"
  if [[ -n "${bad_path}" ]]; then
    echo "ERROR: ${path} contains files not owned by runtime user ${runtime_uid}:${runtime_gid}." >&2
    echo "First mismatched path: ${bad_path}" >&2
    echo "Run: ${ownership_fix}" >&2
    exit 1
  fi

  bad_path="$(find "${path}" -type d ! -perm -u=rwx -print -quit 2>/dev/null || true)"
  if [[ -n "${bad_path}" ]]; then
    echo "ERROR: ${path} contains a directory that is not readable/writable/searchable by its owner." >&2
    echo "First mismatched path: ${bad_path}" >&2
    echo "Run: chmod -R u+rwX ${data_dir} ${host_models_dir}" >&2
    exit 1
  fi
}

if ! mkdir -p "${data_dir}" "${host_models_dir}"; then
  echo "ERROR: could not create host data/model roots." >&2
  echo "Run: sudo mkdir -p ${data_dir} ${host_models_dir} && ${ownership_fix}" >&2
  exit 1
fi

ensure_owned_writable "${data_dir}"
ensure_owned_writable "${host_models_dir}"

mkdir -p \
  "${host_models_dir}/.cache/fast-plate-ocr" \
  "${host_models_dir}/.cache/open-image-models" \
  "${host_models_dir}/torch" \
  "${host_models_dir}/ultralytics"

ensure_owned_writable "${host_models_dir}"

# Default is a full rebuild so the launched image always matches the working tree;
# a cached layer silently shipping stale code to the field is the failure this avoids.
if [[ "${use_cache}" -eq 1 ]]; then
  echo "WARNING: --cached reuses Docker layers; do not use this for a field build." >&2
  docker build -t "${image_tag}" "${root_dir}"
  build_mode="cached"
else
  echo "Building ${image_tag} from scratch (--pull --no-cache); this takes several minutes."
  docker build --pull --no-cache -t "${image_tag}" "${root_dir}"
  build_mode="no-cache"
fi

rm -rf "${deploy_dir}"
mkdir -p "${deploy_dir}"
cp "${env_file}" "${deploy_dir}/showcase.env"

cat > "${deploy_dir}/docker-compose.yml" <<EOF
services:
  heimdall-showcase:
    image: ${image_tag}
    network_mode: host
    user: "${runtime_uid}:${runtime_gid}"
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
  echo "build_mode=${build_mode}"
  echo "image_id=$(docker image inspect --format '{{.Id}}' "${image_tag}")"
  echo "data_dir=${data_dir}"
  echo "host_models_dir=${host_models_dir}"
  echo "runtime_uid=${runtime_uid}"
  echo "runtime_gid=${runtime_gid}"
  echo "runtime_user=${runtime_uid}:${runtime_gid}"
} > "${deploy_dir}/build-info.txt"

echo "Built ${image_tag} and staged ${deploy_dir}/"
echo "Now run ./launch-showcase.sh"
