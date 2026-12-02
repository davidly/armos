#!/bin/bash
# Source from C test build scripts; no PATH changes are needed.
_test_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
target=aarch64-buildroot-linux-gnu
compiler_target="$target"
toolchain="${ARMOS_TOOLCHAIN:-$_test_root/toolchains/aarch64-gcc-14.3.0-macos}"
gcc="$toolchain/bin/$target-gcc"
cxx="$toolchain/bin/$target-g++"
objdump="$toolchain/bin/$target-objdump"
clangxx="${CLANGXX:-/opt/homebrew/opt/llvm/bin/clang++}"
