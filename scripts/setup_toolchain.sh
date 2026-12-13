#!/usr/bin/env bash
# Rootless GPU toolchain in .toolchain/: the Khronos OpenCL headers and iga64 (the Xe
# assembler, from Intel's libigc-tools package). Nothing outside the project is touched.
# The OpenCL runtime itself (intel-opencl-icd) must already be installed.
set -euo pipefail

HEADERS_TAG=v2024.10.24
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/.toolchain"
debs="$(mktemp -d)"
trap 'rm -rf "$debs"' EXIT

mkdir -p "$dest/igc-tools"
if [[ ! -x "$dest/igc-tools/usr/bin/iga64" ]]; then
    (cd "$debs" && apt-get download libigc-tools >/dev/null)
    dpkg-deb -x "$debs"/libigc-tools_*.deb "$dest/igc-tools"
fi
if [[ ! -f "$dest/opencl-headers/CL/cl.h" ]]; then
    rm -rf "$dest/opencl-headers"
    git clone --quiet --depth 1 --branch "$HEADERS_TAG" \
        https://github.com/KhronosGroup/OpenCL-Headers.git "$dest/opencl-headers"
fi
echo "iga64: $dest/igc-tools/usr/bin/iga64"
echo "OpenCL headers: $dest/opencl-headers ($HEADERS_TAG)"
