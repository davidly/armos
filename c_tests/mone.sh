#!/bin/bash
# macOS builds static Linux tests with the native-hosted cross toolchains.
if [ "$(uname -s)" = Darwin ]; then
    exec bash "$(dirname -- "$0")/build-macos.sh" "$@"
fi

for optflag in 0 1 2 3 fast;
do
    mkdir bin"$optflag" 2>/dev/null
    mkdir clangbin"$optflag" 2>/dev/null

    _clangbuild="clang-18 -x c++ $1.c -o clangbin"$optflag"/$1 -O"$optflag" -static -Wno-implicit-const-int-float-conversion -fsigned-char -Wno-format -Wno-format-security -std=c++14 -lm -lstdc++"
    _gnubuild="g++ $1.c -o bin"$optflag"/$1 -O"$optflag" -static -fsigned-char -Wno-format -Wno-format-security"

    # NaN, infinity, and signed-zero checks require IEEE semantics.
    if [ "$1" = nantst ] && [ "$optflag" = fast ]; then
        _clangbuild="$_clangbuild -fno-fast-math"
        _gnubuild="$_gnubuild -fno-fast-math"
    fi

    if [ "$optflag" != "fast" ]; then
        $_clangbuild &
        $_gnubuild &
    else    
        $_clangbuild
        $_gnubuild
    fi
done

echo "Waiting for all processes to complete..."
wait
