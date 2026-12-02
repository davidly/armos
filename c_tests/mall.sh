#!/bin/bash
# macOS builds static Linux tests with the native-hosted cross toolchains.
if [ "$(uname -s)" = Darwin ]; then
    exec bash "$(dirname -- "$0")/build-macos.sh"
fi

for arg in tcmp t e printint sieve simple tmuldiv tpi ts tarray tbits trw trw2 tmmap tstr \
           tdir fileops ttime tm glob tap tsimplef tphi tf ttt td terrno t_setjmp tex \
           tprintf pis mm tao ttypes nantst sleeptm tatomic lenum tregex trename \
           nqueens ff an ba tgets fopentst targs na termiosf wumpus taux tarmops;
do
    echo $arg
    for optflag in 0 1 2 3 fast;
    do
        mkdir bin"$optflag" 2>/dev/null
        mkdir clangbin"$optflag" 2>/dev/null

        _clangbuild="clang-18 -x c++ "$arg".c -o clangbin"$optflag"/"$arg" -O"$optflag" -static -Wno-implicit-const-int-float-conversion -fsigned-char -Wno-format -Wno-format-security -std=c++14 -lm -lstdc++"
        _gnubuild="g++ "$arg".c -o bin"$optflag"/"$arg" -O"$optflag" -static -fsigned-char -Wno-format -Wno-format-security"

        # NaN, infinity, and signed-zero checks require IEEE semantics.
        if [ "$arg" = nantst ] && [ "$optflag" = fast ]; then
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
done

gcc -o e_arm e_arm.s -nostdlib -nostartfiles -nodefaultlibs -march=native -mcpu=native -lpthread -static
gcc -o sieve_arm sieve_arm.s -nostdlib -nostartfiles -nodefaultlibs -march=native -mcpu=native -lpthread -static
gcc -o tttu_arm tttu_arm.s -march=native -mcpu=native -lpthread -static

echo "Waiting for all processes to complete..."
wait

