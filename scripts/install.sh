#!/usr/bin/env bash
set -euo pipefail

ALL_RDNA_ARCHS="gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201"
MIN_CMAKE_VERSION="3.30.0"

ARCH=""
ALL_RDNA=0
MODELS="all"
BUILD_DIR="build-hip"
PRESET=""
SKIP_DOCTOR=0

usage() {
  cat <<'EOF'
Usage: ./scripts/install.sh [options]

Options:
  --arch <targets>     Explicit HIP GPU target(s), semicolon-separated (e.g. gfx1201)
  --all-rdna           Build fat binary for all supported RDNA 2 / 3 / 3.5 / 4 GPUs:
                       gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201
  --models <list>      Value for -DBASALT_MODELS (default: all)
  --build-dir <dir>    Build directory when configuring directly (default: build-hip)
  --preset <name>      Use a specific CMake configure/build preset (e.g. hip-release)
  --skip-doctor        Skip running 'bin/caldera doctor' after build
  -h, --help           Show this help message
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

info() {
  echo "[caldera] $*"
}

version_ge() {
  # Returns 0 if $1 >= $2 (numeric dotted versions)
  local IFS=.
  local i
  local -a v1=($1) v2=($2)
  for ((i = ${#v1[@]}; i < ${#v2[@]}; i++)); do v1[i]=0; done
  for ((i = 0; i < ${#v1[@]}; i++)); do
    local a="${v1[i]:-0}"
    local b="${v2[i]:-0}"
    if ((10#$a > 10#$b)); then return 0; fi
    if ((10#$a < 10#$b)); then return 1; fi
  done
  return 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      [[ $# -ge 2 ]] || die "--arch requires a value"
      ARCH="$2"
      shift 2
      ;;
    --all-rdna)
      ALL_RDNA=1
      shift
      ;;
    --models)
      [[ $# -ge 2 ]] || die "--models requires a value"
      MODELS="$2"
      shift 2
      ;;
    --build-dir)
      [[ $# -ge 2 ]] || die "--build-dir requires a value"
      BUILD_DIR="$2"
      shift 2
      ;;
    --preset)
      [[ $# -ge 2 ]] || die "--preset requires a value"
      PRESET="$2"
      shift 2
      ;;
    --skip-doctor)
      SKIP_DOCTOR=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (run with --help)"
      ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Ensure ROCm bin directory is on PATH when installed in standard locations.
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
if [[ -d "${ROCM_PATH}/bin" ]]; then
  case ":${PATH}:" in
    *":${ROCM_PATH}/bin:"*) ;;
    *) export PATH="${ROCM_PATH}/bin:${PATH}" ;;
  esac
fi

# 1. Check required tools.
command -v hipcc >/dev/null 2>&1 || die "hipcc not found. Install ROCm 7.x+ and ensure \$ROCM_PATH/bin is on PATH."
command -v cmake >/dev/null 2>&1 || die "cmake not found. Install CMake ${MIN_CMAKE_VERSION}+."
command -v ninja >/dev/null 2>&1 || die "ninja not found. Install ninja-build."

CMAKE_VER="$(cmake --version | head -n1 | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | head -n1 || true)"
[[ -n "${CMAKE_VER}" ]] || die "could not determine cmake version"
version_ge "${CMAKE_VER}" "${MIN_CMAKE_VERSION}" || die "cmake ${CMAKE_VER} is too old; need >= ${MIN_CMAKE_VERSION}"

HIPCC_VER="$(hipcc --version 2>&1 | head -n1 || true)"
info "hipcc: ${HIPCC_VER}"
info "cmake: ${CMAKE_VER}"
info "ninja: $(ninja --version)"

if command -v uv >/dev/null 2>&1; then
  info "uv: $(uv --version)"
else
  info "uv not found on PATH; CMake will fetch uv if needed, or install it from https://docs.astral.sh/uv/"
fi

# 2. Resolve GPU architecture targets.
detect_gpu_archs() {
  local raw=""
  if command -v rocm_agent_enumerator >/dev/null 2>&1; then
    raw="$(rocm_agent_enumerator 2>/dev/null || true)"
  elif command -v rocminfo >/dev/null 2>&1; then
    raw="$(rocminfo 2>/dev/null | grep -Eo 'gfx[0-9a-f]+' || true)"
  fi

  local -a found=()
  local line
  while IFS= read -r line; do
    line="${line//$'\r'/}"
    [[ -n "${line}" ]] || continue
    [[ "${line}" == "gfx000" ]] && continue
    case "${line}" in
      gfx1030|gfx1031|gfx1032|gfx1100|gfx1101|gfx1102|gfx1103|gfx1150|gfx1151|gfx1200|gfx1201)
        local dup=0 existing
        for existing in "${found[@]:-}"; do
          if [[ "${existing}" == "${line}" ]]; then
            dup=1
            break
          fi
        done
        if [[ "${dup}" -eq 0 ]]; then
          found+=("${line}")
        fi
        ;;
    esac
  done <<< "${raw}"

  if [[ "${#found[@]}" -eq 0 ]]; then
    return 1
  fi

  local IFS=';'
  echo "${found[*]}"
}

if [[ "${ALL_RDNA}" -eq 1 ]]; then
  TARGET_ARCHS="${ALL_RDNA_ARCHS}"
  info "target architectures (--all-rdna): ${TARGET_ARCHS}"
elif [[ -n "${ARCH}" ]]; then
  TARGET_ARCHS="${ARCH}"
  info "target architectures (--arch): ${TARGET_ARCHS}"
else
  if TARGET_ARCHS="$(detect_gpu_archs)"; then
    info "auto-detected GPU target(s): ${TARGET_ARCHS}"
  else
    die "no supported RDNA 2 / 3 / 3.5 / 4 GPU detected via rocm_agent_enumerator. Pass --arch <gfx...> or --all-rdna."
  fi
fi

# 3. Configure and build.
CMAKE_COMMON_ARGS=(
  "-DBASALT_BACKEND=HIP"
  "-DBASALT_MODELS=${MODELS}"
  "-DBASALT_HIP_ARCHES=${TARGET_ARCHS}"
  "-DCMAKE_HIP_ARCHITECTURES=${TARGET_ARCHS}"
  "-DGPU_TARGETS=${TARGET_ARCHS}"
)

if [[ -n "${PRESET}" ]]; then
  info "configuring with CMake preset '${PRESET}'"
  cmake --preset "${PRESET}" "${CMAKE_COMMON_ARGS[@]}"
  info "building preset '${PRESET}'"
  cmake --build --preset "${PRESET}"
else
  info "configuring in '${BUILD_DIR}' (Ninja, Release)"
  cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER="$(command -v hipcc)" \
    "${CMAKE_COMMON_ARGS[@]}"
  info "building in '${BUILD_DIR}'"
  cmake --build "${BUILD_DIR}"
fi

# 4. Create caldera convenience symlinks alongside basalt binaries.
mkdir -p "${REPO_ROOT}/bin"
if [[ -x "${REPO_ROOT}/bin/basalt" ]]; then
  ln -sfn basalt "${REPO_ROOT}/bin/caldera"
  info "linked bin/caldera -> basalt"
else
  die "expected executable bin/basalt not found after build"
fi

if [[ -x "${REPO_ROOT}/bin/basalt-bench" ]]; then
  ln -sfn basalt-bench "${REPO_ROOT}/bin/caldera-bench"
  info "linked bin/caldera-bench -> basalt-bench"
fi

# 5. Ensure Python server environment exists when uv is available.
if [[ ! -d "${REPO_ROOT}/.venv" ]] && command -v uv >/dev/null 2>&1 && [[ -f "${REPO_ROOT}/pyproject.toml" ]]; then
  info "creating Python environment with uv sync"
  uv sync
fi

# 6. Verify machine setup.
if [[ "${SKIP_DOCTOR}" -eq 0 ]]; then
  info "running bin/caldera doctor"
  "${REPO_ROOT}/bin/caldera" doctor
else
  info "skipping doctor (--skip-doctor)"
fi

info "install complete. Start the server with: bin/caldera serve --config examples/config-16gb.json"
