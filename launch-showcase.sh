#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./launch-showcase.sh [--detach|-d] [--help]

Launch the bundle staged by ./build-showcase.sh. Run ./build-showcase.sh first;
it builds the image and recreates .deployment/.

Examples:
  ./build-showcase.sh              # build image + stage .deployment/
  ./launch-showcase.sh             # run it (foreground)
  ./launch-showcase.sh --detach    # run detached
EOF
}

detach=0
case "${1:-}" in
  --help|-h)
    usage
    exit 0
    ;;
  --detach|-d)
    detach=1
    ;;
  "")
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

if [[ $# -gt 1 ]]; then
  usage >&2
  exit 2
fi

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
deploy_dir="${root_dir}/.deployment"
compose_file="${deploy_dir}/docker-compose.yml"
env_file="${deploy_dir}/showcase.env"

if [[ ! -d "${deploy_dir}" || ! -f "${compose_file}" || ! -f "${env_file}" ]]; then
  echo "ERROR: .deployment/ not found -- run ./build-showcase.sh first (it builds the image and stages the launch bundle)." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
. "${env_file}"
set +a

port="${HEIMDALL_SHOWCASE_PORT:-8000}"
data_dir="${HEIMDALL_SHOWCASE_DATA_DIR:-/data/experiments}"
host_models_dir="${HEIMDALL_SHOWCASE_HOST_MODELS_DIR:-/data/heimdall-models}"

mkdir -p \
  "${data_dir}" \
  "${host_models_dir}/.cache/fast-plate-ocr" \
  "${host_models_dir}/.cache/open-image-models" \
  "${host_models_dir}/torch" \
  "${host_models_dir}/ultralytics"

args=(compose -f "${compose_file}" up)
if [[ "${detach}" -eq 1 ]]; then
  args+=(--detach)
fi

docker "${args[@]}"

host_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [[ -z "${host_ip}" ]]; then
  host_ip="localhost"
fi
echo "UI: http://${host_ip}:${port}/"
