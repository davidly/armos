#!/bin/bash
set -euo pipefail
# Native Apple Silicon macOS host; output is static aarch64 Linux/glibc.
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "This script requires Apple Silicon macOS." >&2
    exit 1
fi
repo="$(cd -- "$(dirname -- "$0")/.." && pwd)"
work=${1:-${TMPDIR:-/tmp}/armos-aarch64-macos-build}
mkdir -p "$work"
work="$(cd "$work" && pwd)"
prefix=${2:-$repo/toolchains/aarch64-gcc-14.3.0-macos}
mkdir -p "$prefix"
prefix="$(cd "$prefix" && pwd)"
target=aarch64-buildroot-linux-gnu
linux=$work/aarch64--glibc--stable-2025.08-1
jobs=${JOBS:-8}
cd "$work"
fetch() {
    local file=$1 url=$2 checksum=$3
    if [ ! -f "$file" ]; then
        curl -fL --retry 3 "$url" -o "$file.part"
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$checksum" "$file" | shasum -a 256 -c -
}
fetch linux-toolchain.tar.xz \
    https://toolchains.bootlin.com/downloads/releases/toolchains/aarch64/tarballs/aarch64--glibc--stable-2025.08-1.tar.xz \
    dfb47eee874eef9e8a7fc042eee4e0a183f444b6bcde6a82fef8f009918389c9
fetch gcc-14.3.0.tar.xz https://ftp.gnu.org/gnu/gcc/gcc-14.3.0/gcc-14.3.0.tar.xz \
    e0dc77297625631ac8e50fa92fffefe899a4eb702592da5c32ef04e2293aca3a
fetch binutils-2.43.1.tar.xz https://ftp.gnu.org/gnu/binutils/binutils-2.43.1.tar.xz \
    13f74202a3c4c51118b797a39ea4200d3f6cfbe224da6d1d95bb938480132dfd
[ -d "$linux" ] || tar -xf linux-toolchain.tar.xz
[ -d gcc-14.3.0 ] || tar -xf gcc-14.3.0.tar.xz
[ -d binutils-2.43.1 ] || tar -xf binutils-2.43.1.tar.xz
mkdir -p "$prefix/$target" binutils-build gcc-build
# Reuse target libraries and headers, never the Linux host executables.
cp -a "$linux/$target/sysroot" "$prefix/$target/"
cp -a "$linux/$target/lib" "$prefix/$target/"
cp -a "$linux/$target/include" "$prefix/$target/"
cd "$work/binutils-build"
if [ ! -f Makefile ]; then
 "$work/binutils-2.43.1/configure" --target="$target" --prefix="$prefix" --with-sysroot="$prefix/$target/sysroot" --with-system-zlib --disable-nls --disable-werror --disable-gdb --disable-sim --disable-gprofng --disable-plugins
fi
make MAKEINFO=true -j"$jobs" all-binutils all-gas all-ld
make MAKEINFO=true install-binutils install-gas install-ld
export PATH="$prefix/bin:$PATH"
cd "$work/gcc-build"
if [ ! -f Makefile ]; then
 "$work/gcc-14.3.0/configure" --target="$target" --prefix="$prefix" --with-sysroot="$prefix/$target/sysroot" --disable-werror --with-system-zlib --with-arch=armv8-a --with-abi=lp64 --disable-libsanitizer --enable-languages=c,c++ --enable-__cxa_atexit --enable-threads=posix --enable-tls --with-gnu-as --with-gnu-ld --disable-multilib --disable-nls --disable-libssp --disable-libquadmath --disable-libquadmath-support --disable-decimal-float --without-zstd --disable-plugin --disable-lto --with-gmp=/opt/homebrew/opt/gmp --with-mpfr=/opt/homebrew/opt/mpfr --with-mpc=/opt/homebrew/opt/libmpc --with-isl=/opt/homebrew/opt/isl
fi
make MAKEINFO=true -j"$jobs" all-gcc
make MAKEINFO=true install-gcc
mkdir -p "$prefix/lib/gcc/$target/14.3.0"
cp -a "$linux/lib/gcc/$target/14.3.0/"*.o "$linux/lib/gcc/$target/14.3.0/"*.a "$prefix/lib/gcc/$target/14.3.0/"
if [ -d "$linux/lib/gcc/$target/14.3.0/finclude" ]; then
 cp -a "$linux/lib/gcc/$target/14.3.0/finclude" "$prefix/lib/gcc/$target/14.3.0/"
fi
for tool in gcc g++; do
 ln -sf "$target-$tool" "$prefix/bin/aarch64-linux-gnu-$tool"
done
printf 'Installed macOS aarch64 C/C++ toolchain: %s\n' "$prefix"
