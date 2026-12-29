#!/usr/bin/env bash
set -euo pipefail

# Local build & packaging script for the Debian 12 (bookworm) Panfrost Vulkan ICD
# (headed + kraid variant), matching .github/workflows/panfrost-vulkan-icd-bookworm.yml:
#   -Dplatforms=x11,wayland
#   -Dpanfrost-rust=true
#
# By default, this script launches a debian:bookworm container via docker (or podman)
# and writes the staged artifacts and tarball to ./out/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DOCKER_IMAGE="${DOCKER_IMAGE:-debian:bookworm}"
BUILD_DIR="${BUILD_DIR:-build-bookworm-headed-kraid}"
OUT_DIR="${OUT_DIR:-out}"
CACHE_DIR="${CACHE_DIR:-.cache/bookworm-icd}"
TARBALL_NAME="${TARBALL_NAME:-panfrost-vulkan-icd-bookworm-headed-kraid.tar.xz}"
RUSTC_BINDGEN_URL="${RUSTC_BINDGEN_URL:-https://github.com/leegao/mesa-upstream/releases/download/bookworm-bundle-20261127-fb37da3-1795758566/rustc-bindgen.tar.xz}"
RUSTC_BINDGEN_TARBALL="${RUSTC_BINDGEN_TARBALL:-}"

IN_CONTAINER=0
CLEAN=0
SKIP_SMOKE=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Build and package the headed+kraid libvulkan_panfrost.so ICD for Debian bookworm.

Options:
  --clean          Remove the build directory before configuring
  --skip-smoke     Skip symbol check, ldd, and panfrost_vk_compile smoke test
  --build-dir DIR  Meson build directory relative to repo root (default: ${BUILD_DIR})
  --out-dir DIR    Output directory relative to repo root (default: ${OUT_DIR})
  --in-container   Run build steps directly in the current environment (must be bookworm)
  -h, --help       Show this help message

Environment variables:
  DOCKER_IMAGE           Container image (default: ${DOCKER_IMAGE})
  CONTAINER_TOOL         docker or podman (auto-detected if unset)
  CACHE_DIR              Directory for caching downloaded rustc-bindgen bundle (default: ${CACHE_DIR})
  TARBALL_NAME           Output tarball filename (default: ${TARBALL_NAME})
  RUSTC_BINDGEN_URL      URL for rustc-bindgen.tar.xz
  RUSTC_BINDGEN_TARBALL  Local path to rustc-bindgen.tar.xz (relative to repo root or absolute)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean)
      CLEAN=1
      shift
      ;;
    --skip-smoke)
      SKIP_SMOKE=1
      shift
      ;;
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --in-container)
      IN_CONTAINER=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

run_in_container() {
  cd "$REPO_ROOT"

  if [[ ! -f predownloaded/spirv-tools.tar.xz ]]; then
    echo "Error: missing predownloaded/spirv-tools.tar.xz" >&2
    exit 1
  fi
  if [[ "$SKIP_SMOKE" -eq 0 && ! -f comp_rep_minimal.spv ]]; then
    echo "Error: missing comp_rep_minimal.spv (pass --skip-smoke to bypass)" >&2
    exit 1
  fi

  cleanup_owner() {
    if [[ -n "${HOST_UID:-}" && -n "${HOST_GID:-}" ]]; then
      for p in "$BUILD_DIR" "$OUT_DIR" "$CACHE_DIR"; do
        if [[ -e "$p" ]]; then
          chown -R "${HOST_UID}:${HOST_GID}" "$p" || true
        fi
      done
    fi
  }
  trap cleanup_owner EXIT

  echo "==> Installing base tools"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y --no-install-recommends \
    ca-certificates curl gnupg git

  echo "==> Installing build dependencies (LLVM 15)"
  apt-get install -y --no-install-recommends \
    build-essential pkg-config bison flex libdrm-dev libelf-dev \
    zlib1g-dev libexpat1-dev python3 python3-pip python3-venv \
    spirv-headers glslang-tools xz-utils
  curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
    | gpg --dearmor -o /usr/share/keyrings/llvm.gpg
  echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/bookworm/ llvm-toolchain-bookworm-15 main" \
    > /etc/apt/sources.list.d/llvm-15.list
  apt-get update
  apt-get install -y --no-install-recommends \
    llvm-15-dev libclang-15-dev libclc-15-dev libllvmspirvlib-15-dev
  pip install --break-system-packages meson ninja mako packaging PyYAML

  echo "==> Installing X11 and Wayland WSI dependencies (headed)"
  apt-get install -y --no-install-recommends \
    libx11-dev libx11-xcb-dev libxext-dev libxfixes-dev libxshmfence-dev \
    libxrandr-dev libxcb-dri3-dev libxcb-present-dev libxcb-randr0-dev \
    libxcb-shm0-dev libxcb-sync-dev libxcb-xfixes0-dev libxcb-keysyms1-dev \
    libwayland-dev wayland-protocols

  echo "==> Installing Rust (>= 1.85) and bindgen from bundle"
  local bundle_path
  if [[ -n "$RUSTC_BINDGEN_TARBALL" ]]; then
    bundle_path="$RUSTC_BINDGEN_TARBALL"
    if [[ ! -f "$bundle_path" ]]; then
      echo "Error: RUSTC_BINDGEN_TARBALL not found: $bundle_path" >&2
      exit 1
    fi
  else
    mkdir -p "$CACHE_DIR"
    bundle_path="${CACHE_DIR}/rustc-bindgen.tar.xz"
    if [[ ! -f "$bundle_path" ]]; then
      echo "Downloading ${RUSTC_BINDGEN_URL} -> ${bundle_path}"
      curl -fsSL "$RUSTC_BINDGEN_URL" -o "${bundle_path}.tmp"
      mv "${bundle_path}.tmp" "$bundle_path"
    else
      echo "Using cached bundle: ${bundle_path}"
    fi
  fi

  tar -xf "$bundle_path" -C /tmp
  rm -rf /tmp/rustc
  mkdir -p /tmp/rustc
  tar -xf /tmp/rustc-1.85.1-x86_64.tar.xz -C /tmp/rustc
  export PATH="/tmp/rustc/bin:${PATH}"
  install -m 0755 /tmp/bindgen /usr/local/bin/bindgen
  rustc --version
  cargo --version
  bindgen --version

  echo "==> Installing prebuilt SPIRV-Tools 2024.1 from bundle"
  tar -xf predownloaded/spirv-tools.tar.xz -C /tmp
  dpkg -i --force-overwrite /tmp/debs/spirv-tools-2024_2024.1_amd64.deb
  pkg-config --modversion SPIRV-Tools

  if [[ "$CLEAN" -eq 1 && -d "$BUILD_DIR" ]]; then
    echo "==> Cleaning ${BUILD_DIR}"
    rm -rf "$BUILD_DIR"
  fi

  if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
    echo "==> Configuring Meson in ${BUILD_DIR}"
    LLVM_CONFIG=/usr/bin/llvm-config-15 meson setup "$BUILD_DIR" . \
      -Dbuildtype=release \
      -Dplatforms=x11,wayland \
      -Dglx=disabled \
      -Degl=disabled \
      -Dgallium-drivers= \
      -Dvulkan-drivers=panfrost \
      -Dprecomp-compiler=enabled \
      -Dpanfrost-rust=true \
      -Dllvm=enabled \
      -Dmesa-clc-bundle-headers=enabled
  else
    echo "==> Reusing existing Meson build directory: ${BUILD_DIR}"
  fi

  echo "==> Building libvulkan_panfrost.so, ICD manifests, and panfrost_vk_compile"
  ninja -C "$BUILD_DIR" \
    src/panfrost/vulkan/libvulkan_panfrost.so \
    src/panfrost/vulkan/panfrost_icd.x86_64.json \
    src/panfrost/vulkan/panfrost_devenv_icd.x86_64.json \
    src/panfrost/clc/panfrost_vk_compile

  local icd_so="${BUILD_DIR}/src/panfrost/vulkan/libvulkan_panfrost.so"
  local dev_json="${BUILD_DIR}/src/panfrost/vulkan/panfrost_devenv_icd.x86_64.json"
  local icd_json="${BUILD_DIR}/src/panfrost/vulkan/panfrost_icd.x86_64.json"
  local vk_compile="${BUILD_DIR}/src/panfrost/clc/panfrost_vk_compile"

  if [[ "$SKIP_SMOKE" -eq 0 ]]; then
    echo "==> Running smoke tests"
    test -f "$icd_so"
    test -f "$dev_json"
    python3 bin/symbols-check.py \
      --lib "$icd_so" \
      --symbols-file src/vulkan/vulkan-icd-symbols.txt \
      --nm nm
    nm -D "$icd_so" | grep -q vk_icdGetInstanceProcAddr
    nm -D "$icd_so" | grep -q vk_icdNegotiateLoaderICDInterfaceVersion
    ldd "$icd_so"
    "$vk_compile" --arch 11 comp_rep_minimal.spv /tmp/comp_rep.bin
    test -s /tmp/comp_rep.bin
  fi

  echo "==> Staging and packaging artifacts"
  local stage_dir="${OUT_DIR}/stage-panfrost-vulkan-icd-bookworm-headed-kraid"
  rm -rf "$stage_dir"
  mkdir -p "$stage_dir"
  cp "$icd_so" "$icd_json" "$dev_json" "$vk_compile" "$stage_dir/"
  tar -cJf "${OUT_DIR}/${TARBALL_NAME}" -C "$stage_dir" .
  ls -lh "$stage_dir" "${OUT_DIR}/${TARBALL_NAME}"
}

if [[ "$IN_CONTAINER" -eq 1 ]]; then
  run_in_container
  exit 0
fi

# Host launcher: run inside debian:bookworm container.
if [[ -z "${CONTAINER_TOOL:-}" ]]; then
  if command -v docker >/dev/null 2>&1; then
    CONTAINER_TOOL=docker
  elif command -v podman >/dev/null 2>&1; then
    CONTAINER_TOOL=podman
  else
    echo "Error: neither docker nor podman found (install one or run with --in-container inside bookworm)" >&2
    exit 1
  fi
fi

ARGS=(--in-container --build-dir "$BUILD_DIR" --out-dir "$OUT_DIR")
if [[ "$CLEAN" -eq 1 ]]; then
  ARGS+=(--clean)
fi
if [[ "$SKIP_SMOKE" -eq 1 ]]; then
  ARGS+=(--skip-smoke)
fi

EXTRA_MOUNTS=()
CONTAINER_TARBALL="$RUSTC_BINDGEN_TARBALL"
if [[ -n "$RUSTC_BINDGEN_TARBALL" && "$RUSTC_BINDGEN_TARBALL" = /* ]]; then
  EXTRA_MOUNTS+=(-v "${RUSTC_BINDGEN_TARBALL}:/tmp/input-rustc-bindgen.tar.xz:ro")
  CONTAINER_TARBALL="/tmp/input-rustc-bindgen.tar.xz"
fi

echo "==> Launching ${CONTAINER_TOOL} (${DOCKER_IMAGE}) to build headed+kraid ICD"
exec "$CONTAINER_TOOL" run --rm \
  -v "${REPO_ROOT}:/work" \
  "${EXTRA_MOUNTS[@]}" \
  -w /work \
  -e "HOST_UID=$(id -u)" \
  -e "HOST_GID=$(id -g)" \
  -e "CACHE_DIR=${CACHE_DIR}" \
  -e "TARBALL_NAME=${TARBALL_NAME}" \
  -e "RUSTC_BINDGEN_URL=${RUSTC_BINDGEN_URL}" \
  -e "RUSTC_BINDGEN_TARBALL=${CONTAINER_TARBALL}" \
  "$DOCKER_IMAGE" \
  bash /work/bin/build-panfrost-vulkan-icd-bookworm.sh "${ARGS[@]}"
