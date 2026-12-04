#!/bin/bash
set -euo pipefail

if [ "$#" -ne 1 ] || [ -z "$1" ]; then
    echo "Usage: $0 source-basename" >&2
    exit 2
fi

source "$(dirname -- "$0")/../tools/test-toolchain.sh"
source_file="$1.s"
if [ ! -f "$source_file" ]; then
    echo "Source not found: $source_file" >&2
    exit 1
fi

link_flags=()
if grep -Eq '^[[:blank:]]*_start[[:blank:]]*:' -- "$source_file"; then
    link_flags+=(-nostdlib)
fi
"$gcc" "$source_file" -static -march=armv8-a -pthread "${link_flags[@]}" -o "$1"

if [ "${BUILD_LISTINGS:-0}" = 1 ]; then
    "$objdump" -d "$1" > "$1.txt"
fi
