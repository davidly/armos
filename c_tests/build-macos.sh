#!/bin/bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$script_dir"
source "$script_dir/../tools/test-toolchain.sh"
prefix=""
for compiler in "$cxx" "$clangxx"; do
    [ -x "$compiler" ] || { echo "Missing compiler: $compiler" >&2; exit 1; }
done
if [ "$#" -gt 0 ]; then
    apps=("$1")
    shift
else
    apps=(tcmp t e printint sieve simple tmuldiv tpi ts tarray tbits trw trw2 tmmap tstr tdir fileops ttime tm glob tap tsimplef tphi tf ttt td terrno t_setjmp tex tprintf pis mm tao ttypes nantst sleeptm tatomic lenum tregex trename nqueens ff an ba tgets fopentst targs na termiosf wumpus taux tarmops fact hidave mandle mm_old nq1d tfo tld tpopcnt triangle tunwind)
fi
opts=("${1:-all}")
if [ "${opts[0]}" = all ]; then opts=(0 1 2 3 fast); fi
build_one() {
    local app=$1 opt=$2
    local -a common gnu_flags clang_flags
    case "$opt" in 0|1|2|3|fast) ;; *) echo "Invalid optimization: $opt" >&2; exit 2;; esac
    common=(-O"$opt" -static -fsigned-char -Wno-format -Wno-format-security
            -ffunction-sections -fdata-sections -Wl,--gc-sections -std=c++14)
    # This test depends on IEEE NaN, infinity, and signed-zero behavior.
    if [ "$app" = nantst ] && [ "$opt" = fast ]; then common+=(-fno-fast-math); fi
    gnu_flags=(-march=armv8-a -mno-outline-atomics)
    clang_flags=(-march=armv8-a -mno-outline-atomics)
    mkdir -p "${prefix}bin$opt" "${prefix}clangbin$opt"
    echo "$app -O$opt (GCC and Clang)"
    "$cxx" -x c++ "${common[@]}" "${gnu_flags[@]}" "$app.c" -o "${prefix}bin$opt/$app" -lm -pthread
    "$clangxx" --target="$compiler_target" --sysroot="$toolchain/$target/sysroot" \
        --gcc-toolchain="$toolchain" --ld-path="$toolchain/bin/$target-ld" \
        -x c++ "${common[@]}" "${clang_flags[@]}" -Wno-implicit-const-int-float-conversion \
        "$app.c" -o "${prefix}clangbin$opt/$app" -lm -pthread
}
for app in "${apps[@]}"; do
    [ -f "$app.c" ] || { echo "Missing source: $app.c" >&2; exit 1; }
    pids=()
    for opt in "${opts[@]}"; do
        build_one "$app" "$opt" &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    [ "$status" -eq 0 ] || exit "$status"
done
# Build hand-written instruction tests on a complete suite build.
if [ "${#apps[@]}" -gt 1 ]; then
    for app in e_arm sieve_arm tdczva; do
        "$gcc" "$app.s" -o "$app" -nostdlib -static -march=armv8-a
    done
    "$gcc" tttu_arm.s -o tttu_arm -static -march=armv8-a -pthread
    "$gcc" tfpnan_arm.s -o tfpnan_arm -static -march=armv8-a
fi
