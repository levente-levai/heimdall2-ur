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
build_info_file="${deploy_dir}/build-info.txt"

if [[ ! -d "${deploy_dir}" || ! -f "${compose_file}" || ! -f "${env_file}" || ! -f "${build_info_file}" ]]; then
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
runtime_uid="$(sed -n 's/^runtime_uid=//p' "${build_info_file}" | head -n 1)"
runtime_gid="$(sed -n 's/^runtime_gid=//p' "${build_info_file}" | head -n 1)"

if [[ -z "${runtime_uid}" || -z "${runtime_gid}" ]]; then
  echo "ERROR: .deployment/build-info.txt is missing runtime_uid/runtime_gid -- run ./build-showcase.sh again." >&2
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
