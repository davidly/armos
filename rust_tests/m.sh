#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 source-basename [0|1|2|3]" >&2
    exit 2
fi
opt=${2:-2}
case "$opt" in 0|1|2|3) ;; *) echo "Invalid optimization level: $opt" >&2; exit 2;; esac
source ../tools/test-toolchain.sh
rustc=${RUSTC:-rustc}
if ! command -v "$rustc" >/dev/null && [ -z "${RUSTC:-}" ] && [ -x "$HOME/.cargo/bin/rustc" ]; then
    rustc="$HOME/.cargo/bin/rustc"
fi
if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = aarch64 ] && [ -z "${ARMOS_TOOLCHAIN:-}" ] && [ ! -x "$gcc" ]; then
    gcc=$(command -v gcc)
fi
mkdir -p "bin$opt"
"$rustc" --edition 2021 -A unknown_lints -A linker_messages --target aarch64-unknown-linux-gnu --emit=asm,link --out-dir "bin$opt" \
    -C linker="$gcc" -C target-feature=+crt-static -C relocation-model=static \
    -C link-arg=-no-pie -C overflow-checks=off -C opt-level="$opt" "$1.rs"
