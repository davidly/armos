# ArmOS
Runs Linux Arm64 binaries on platforms including Windows on x32/AMD64/ARM64, macOS on Apple silicon, Linux on RISC-V64, Arm32, Arm64, AMD64, etc.

ArmOS is a C++ app that can load and run standard/ELF Linux Arm64 binaries on other platforms. It emulates the Arm64 ISA and Linux syscalls sufficiently for many small apps to work.

## Caveats
* Only a subset (perhaps 50%) of Base and SIMD&FP instructions are implemented. Specifically, those instructions the g++, Clang-14, Clang-18, and Rust compilers emit for the test apps in this repo along with their language runtimes. It's not too hard to find new C++ or Rust programs that won't run because the instructions they require aren't implemented.
* Linux emulation is limited to one core with one thread. Syscalls for time, file system, mmap, brk, and other basic services exist, but there is no support for threads, child process creation, networking, and a long list of other basic system services.
* Apps must be linked static; ArmOS doesn't load dependent libraries at runtime. Use -static with ld, clang, or g++. Use -C target-feature=+crt-static for Rust apps.

## Usage

    usage: armos <armos arguments> <elf_executable> <app arguments>

    arguments:   -e     just show information about the elf executable; don't actually run it   
                 -h:X   # of meg for the heap (brk space). 0..1024 are valid. default is 40                 
                 -i     if -t is set, also enables arm64 instruction tracing                 
                 -m:X   # of meg for mmap space. 0..1024 are valid. default is 40                 
                 -p     shows performance information at app exit                 
                 -t     enable debug tracing to armos.log                 
                 -v     used with -e shows verbose information (e.g. symbols)

## Files

    arm64.cxx       Arm64 emulator
    arm64.hxx       Header for Arm64 emulator
    armos.cxx       Main app and Linux emulation
    armos.h         Header for main app and Linux emulation
    djl_os.hxx      Cross-platform utilities
    djltrace.hxx    Tracing to a log file
    djl_con.hxx     Console keyboard and terminal abstractions and utilities
    djl_mmap.hxx    Simplistic helper class for Linux mmap calls
    djl_128.hxx     Helper class for 128-bit integer multiply and divide
    fp_rounding.hxx Floating-point math for the rounding modes set by fesetround()
    m.bat           builds a debug version of ArmOS on Windows
    mr.bat          builds a release version of ArmOS on Windows
    m.sh            builds a debug version on Linux or macOS
    mr.sh           builds a release version on Linux or macOS
    runall.bat      runs all the tests on Windows. First copy test binaries from a Linux machine.
    runall.sh       runs all the tests on Linux and macOS. If not on Arm64, first copy test binaries.
    words.txt       used by test apps
    tp.bas          used by the BA test app

## Validation
* I've tested on AMD64 and Arm64 machines running Windows along with AMD64, Arm32, Arm64, and RISC-V64 machines running Linux. I also tested on an M3 macOS 15.0 BuildVersion 24A335.
* The c_tests folder has a number of C and C++ apps that can be built with mall.sh (make all) on an Arm64 Linux machine. The Apple Silicon macOS cross-compilation setup below also builds these tests. These apps are built with various optimization flags: -O0, -O1, -O2, -O3, and -Ofast. Each variation utilizes different Arm64 instructions, which improves test coverage.
* The rust_tests folder has a number of Rust apps that can be built with mall.sh on an Arm64 Linux machine. The apps are built with optimization levels 0, 1, 2, and 3 using -C opt-level=.
* I've also tested with emulators found in my sister repos: NTVAO (Apple 1 + 6502), NTVCM (CP/M 2.2 + 8080/Z80), NTVDM (MS-DOS 3.x + 8086), RVOS (Linux + RISC-V64). ArmOS runs all of these emulators when they are compiled for Arm64 (tested with g++ and clang optimization flags -O2, -O3, and -Ofast). ArmOS also runs itself recursively an arbitrary number of times. RVOS runs ArmOS when it's compiled for RISC-V64. I've validated ArmOS running RVOS running NTVDM running NTVCM running Turbo Pascal for CP/M 2.2; performance isn't great.
* Testing of ArmOS on Windows is done with the Microsoft C++ compiler. On Linux I use g++ and clang. On macOS I use the native clang C++ compiler g++ maps to. C/C++ tests can be built on Arm64 Linux or cross-compiled on Apple Silicon macOS as described below; Rust tests are built separately.
* CoreMark runs with correct results about 50x slower than native speed: [https://github.com/eembc/coremark/tree/main](https://github.com/eembc/coremark/tree/main) Note that the Makefile must be updated to link the binary -static.

## C/C++ Tests
    tcmp        tests comparisons of various integer and floating point types
    e           computes digits of the irrational number e
    printint    prints an integer
    sieve       finds prime numbers
    simple      show arguments and environment variables
    tmuldiv     tests integer multiply and divide of various widths
    tpi         finds digits of the irrational number PI
    pis         finds hexadecimal digits of PI
    ts          tests bit shifting
    tarray      tests array access
    tbits       tests bitwise operations
    trw         tests file I/O using open/read/write/close
    fileops     tests file I/O using fopen/fread/fwrite/fclose
    tmmap       tests mmap, mremap, munmap Linux syscalls using patterns clib uses for its heap
    tsimplef    simple test for floats
    tatomoc     tests some C++ atomic operations and mutexes
    sleeptm     tests high_resolution_clock, nanosleep(), times(), and getrusage()
    tstr        tests various string functions: strlen, strchr, strrchr, memcpy, memcmp, printf
    ttime       tests localtime() and timezones
    tm          tests malloc and free
    glob        tests C++ global variables
    tap         finds digits of the irrational number ap
    ttt         proves you can't win at tic-tac-toe if the opponent is competent
    tf          tests single-precision floating point
    td          tests double-precision floating point
    t           tests math and logical operators on a variety of integer types
    lenum       tests linux filesystem enumeration functions
    tphi        finds digits of the irrational number phi
    terrno      tests errno
    t_setjmp    tests setjmp
    tex         tests C++ exceptions
    an          finds anagrams
    words.txt   list of English words used by various test programs including an
    ba          simplistic BASIC interpreter and compiler (targets 6502, 8080, 8086, x32, x64, arm32, arm64, RISC-V64)
    mm          floating point and integer matrix multiplication
    tp.bas      BASIC test program for BA
    mall.sh     builds the C/C++ test apps in both g++ and clang with 5 different optimization levels
    
## Rust Tests
    e           computes digits of the irrational number e
    ttt         proves you can't win at tic-tac-toe if the opponent is competent
    fileops     tests file I/O
    ato         tests atomic instructions
    tap         finds digits of the irrational number ap
    real        tests floating point operations
    tphi        finds digits of the irrational number ap
    mysort      sorts strings in a text file
    mall.sh     builds the Rust test apps with 4 different optimization levels

## NoClib
The noclib folder has some source files for creating C apps that don't link with clib. This was useful when bootstrapping the emulator because it couldn't yet run the many of instructions clib uses between _start() and main(). There really isn't much utility in this anymore since ArmOS runs clib fine.

    djlclib.h      declares C constants found in standard C headers
    djlclib.c      implements a subset of the C runtime
    noclib.s       implements _start() and a subset of the C runtime
    m.sh           the shell script below to build an app with noclib.

Apps can be built using noclib with a shell script like this:
~~~~
cc -fsigned-char -Og -S -I . $1.c
cc -fsigned-char -Og -S -I . djlclib.c
as -o noclib.o noclib.s
as -o $1.o $1.s
as -o djlclib.o djlclib.s
ld -static -o $1 $1.o noclib.o djlclib.o
~~~~
    
## FAQ
* Why did you build this? I wanted to learn about Arm64.
* What use is this emulator? Not much beyond a learning tool. Oh, and it's kind of neat to run Arm64 apps on non-Arm64 CPUs.
* Wow, the emulator looks really slow. Why? I strived for clarity rather than performance. This is espcially true for SIMD instructions.
* Will you implement the full instruction set? I currently plan to, if I can find a reasonable way to test it. Testing combines real applications with focused assembly and inline-assembly instruction regressions.
* This is very silly but/so I'd like to help. I would appreciate pull requests to complete the full instruction set, reuse more code, and improve performance.
    

## Building C/C++ tests on Apple Silicon macOS

Install Xcode Command Line Tools and Homebrew prerequisites, then build the native macOS GCC 14.3 / binutils 2.43.1 cross-toolchain:

```sh
xcode-select --install # If developer tools are not already installed.
brew install gmp mpfr libmpc isl llvm
cd ~/github/armos
bash tools/build-macos-toolchain.sh
cd c_tests
bash mall.sh                 # GCC and Clang; -O0, -O1, -O2, -O3, -Ofast; assembly tests
bash mone.sh tatomic         # one test, both compilers, all levels
bash build-macos.sh tatomic 2 # one test at -O2
```

The toolchain produces static ARM64 Linux/glibc executables in `bin*` and `clangbin*`. It reuses checksum-verified Bootlin 2025.08 target headers/libraries and builds native macOS compiler tools from checksum-verified GNU sources. It does not run Linux compiler executables. Build work defaults to a temporary directory; pass `[work-directory [install-prefix]]` to the toolchain builder to override it. Set `JOBS` to control build parallelism. The installed toolchain defaults to `toolchains/aarch64-gcc-14.3.0-macos`; `ARMOS_TOOLCHAIN` overrides test builds. `CLANGXX` overrides `/opt/homebrew/opt/llvm/bin/clang++`. These builders install C/C++ support; Fortran and Rust are separate.

Build the emulator with `./mr.sh`, then run tests from the repository root, e.g. `./armos c_tests/bin2/tatomic` and `./armos c_tests/clangbin2/tatomic`. The existing `runall.sh` also runs Rust tests and compares with its historical baseline; compiler, libc, timing, and filesystem differences may require reviewing that comparison. `nantst` keeps IEEE floating-point behavior even at `-Ofast`. The Linux and macOS build paths append `-fno-fast-math` for this test; its `binfast`/`clangbinfast` baseline sections use the same IEEE expectations as `-O3`.

Local validation reports are kept in `c_tests/macos-validation/` and are not part of the source checkout. The December 1, 2026 run built all 520 C/C++ binaries, passed all four assembly tests, and passed all 490 automated C runs. The former Clang `wcsstr` failures were traced to vector `UMULL`/`UMULL2` storing products of 32-bit inputs in 32-bit lanes instead of their required 64-bit lanes, corrupting the alphabet buffer before the search. The widened stores are now correct.

ARMOS implements scalar single/double-precision `FRINTN` and `FCVTNS` (32/64-bit signed integer destinations), plus signed pairwise `SMINP`/`SMAXP` for all six vector arrangements. `c_tests/tarmops.c` checks ties-to-even rounding, signed zeros, infinities, NaNs, conversion saturation, zero-register writes, source/destination overlap, signed lane extrema, clearing unused lanes, and `UMULL`/`UMULL2` widening across all lane widths and source/destination overlaps. Its 1,184 checks pass with both compilers at every optimization level and natively on this Mac's ARM processor. Build it with `bash c_tests/build-macos.sh tarmops` and run it with `./armos c_tests/bin2/tarmops`.

The setup also fixes `DC ZVA` block size/alignment and treats `CHKFEAT` as a no-op when guarded control stacks are absent; `c_tests/tdczva.s` covers those startup fixes. Terminal/interactive applications are compiled but require separate interactive testing.


## Parallel regression tests

Python 3.7 or newer runs the regression tests on macOS, Linux, and Windows.
Build the emulator and guest test binaries first using the instructions above.
From the repository root:

```sh
python3 runall.py -j 4
python3 runall.py --only nantst --opt fast -j 4
python3 runall.py --suite c --no-compare -j 4
python3 runall.py --list
```

On Windows use `py -3 runall.py` (or `python runall.py`). Existing `runall.sh`
and `runall.bat` commands are thin launchers and forward their arguments.
Python owns the test lists, scheduling, output collection, and baseline comparison;
there is no separate shell/batch test list. `test_suites.json` defines this
repository's suites. The identical `runall.py` engine is vendored in each emulator
repository so normal testing needs no sibling checkout or Python packages.

The default worker count is the smaller of eight and the CPU count. Output is
collected in the original test order, regardless of completion order. The
`scheduling` policies in `test_suites.json` identify filesystem readers, writers,
and tests that can run freely. Writers that share a fixture group retain their
original order. Different fixture groups (for example `trw.dat`, `trw2.dat`, and
`sorted.txt`) can overlap, as can unrelated CPU tests. Directory scanners read
all fixture groups and exclude writers, while other readers can overlap them.
Waiting for a resource does not occupy a worker, so the scheduler can run
independent tests further down the queue.

`sleeptm` runs in parallel: its busy loop stops after elapsed wall time, so it
does not require a dedicated core. Explicit barriers and interactive terminal
tests still drain the pool. Scripts retain a global barrier unless their segment
explicitly sets `serial: false` and has an audited scheduling policy.
Noninteractive terminal tests are skipped without draining it. A checkout lock
prevents two runners from modifying the same fixtures simultaneously. `--list` shows resource constraints and global barriers.
Profiles without an audited scheduling policy retain the conservative legacy behavior.

The original transcript filenames and baselines are retained. Each transcript
also has a `.stderr` companion, and mismatches produce a `.diff`. A JSON results
report records test status, commands, exit codes, and duration. Comparison
normalizes checkout prefixes, inherited host timezone observations, address fields,
and file-search metadata; filenames and source sizes remain checked. Optional
termios header features accept only their known constant values. m68's compiler
transcript also ignores blank lines in legacy compiler banners.

The deliberately overflow-heavy `ttypes` test documents compiler-dependent
results. Comparison permits bounded float rounding (relative tolerance `2e-6`)
and `sumB` variations for its affected `int32/int16`, `uint32/int32`, and
`uint64/float` pairs, while preserving the operation, types, dimensions, other
integer totals, and row count. Rust's `r32 acos` display permits `1e-6` relative
rounding. These are specific field rules, not a general numeric tolerance;
NaN/infinity, signed zero, missing rows, matrix results, and other output remain
strict. The JSON report records accepted numeric-line counts, and raw transcripts
retain the original values.

`--output-dir PATH` places reports outside the checkout. A nonzero runner exit
status indicates execution failures or remaining baseline differences.

`--only` accepts an application name or test-name glob (quote globs in the shell).
`--opt` selects optimization levels; both options disable full-suite baseline
comparison because they produce partial transcripts. Repeat `--suite` to select
multiple suites; use `--list` to inspect their tests. `--no-compare` checks execution
without comparing historical output. Missing binaries fail by default;
`--skip-missing` explicitly reports them as skipped. `--timeout SECONDS` limits
each process and kills its process tree on expiry; the default is unlimited.

The default run also discovers every `tests/test_*.py` module in the `unit`
suite. Failures fail the overall command; optional dependencies and platform
checks retain their prerequisite skips. `--suite unit` runs only Python tests;
`--skip-unit-tests` runs only guest regressions. Both options also work with
`runall.bat`. Modules in a unittest segment's `opt_in_modules` run only when
named with `--enable-unit-test MODULE` (repeatable); `--list` shows them.
`test_matrix_sqrt` is opt-in because it compiles `c_tests/mm.c` natively with
a sanitizer, which can take minutes on small hosts under a parallel run.
Unit diagnostics and status appear under `tests/unit_tests.txt`,
`tests/unit_tests.txt.stderr`, and `runall_results.json` (or `--output-dir`).
Unit diagnostics have no
historical baseline; guest transcripts and baseline checks are retained.

Audited modules that use isolated fixtures start alongside guest work in the
same worker pool. New modules stay behind guest execution until audited in
`guest_safe_modules`. Modules that modify shared artifacts remain isolated;
Selected modules with independent methods are split into separate Python
processes (`split_modules`); discovery still finds every method automatically,
and unittest initializes its fixtures in each process. Other modules keep their
class fixtures together. Reports retain their original order.

`-j` defaults to all CPUs available to the process, respecting CPU affinity
where supported; `-j N` sets an explicit worker count. Long random-program
checks compile their fast and reference harnesses concurrently when more than
one worker is available. Coverage and corpus sizes remain unchanged.

The positional emulator selection is retained, for example `python3 runall.py nested`
or `python3 runall.py rvos` where supported by the built guest emulators. `native`
executes test binaries directly on a compatible host. `--emulator PATH` overrides
the executable, and repeatable `--emulator-arg=-h:200` supplies arguments.

Runner scheduling, ordering, fixtures, failure handling, and timeout behavior can
be checked without building guest programs:

```sh
python3 -m unittest discover -s tests -p test_runall.py
```


### Cross-built nested emulators

With all sibling emulator checkouts and their cross-compilers installed, build
all six emulators for all six ISAs from the rvos checkout. The same command also
builds the ntvdm (8086 + DOS), ntvcm (Z80 + CP/M) and ntvao (6502 + Apple 1)
emulators from their sibling checkouts for each ISA:

```sh
python3 tools/build-nested-emulators.py -j 4
```

The builder writes `<target-repository>/bin/<inner-emulator>`; 32-bit x86 uses
`x64os/x32bin/<inner-emulator>` alongside the x64 `bin` directory. m68's startup
and newlib BSP objects are built privately, without replacing test objects.
`--target m68` or `--inner rvos` restricts the matrix (both are repeatable);
`--inner` also accepts ntvdm, ntvcm and ntvao.
`--build-dir PATH` retains objects and logs at a chosen location; the default is
a fresh temporary directory. `NESTED_<TARGET>_CXX` overrides a target compiler,
for example `NESTED_RVOS_CXX=/usr/bin/riscv64-linux-gnu-g++`.

In the repository whose test suite you want to run, choose the outer emulator:

```sh
python3 runall.py --outer rvos -j 4
python3 runall.py rvos --only tcmp --opt 2 --no-compare
python3 runall.py nested --only tcmp --opt 2 --no-compare
```

`--outer rvos` and positional `rvos` select the sibling RISC-V host executable
and its `bin/<this-emulator>` binary, even when this emulator is rvos itself.
`nested` selects this emulator as the outer host. Omitting an outer/mode retains
normal execution through the host executable. `--emulator PATH` overrides the
outer executable while retaining automatic inner-binary selection. Legacy
suffixed binary locations are fallback options; canonical `bin` builds win.
For x32 tests use `--variant x32os`; as an outer host, `--outer x32os` selects
`x64os/x32bin/<inner-emulator>`.

## Local Linux-target test builds on WSL and Windows

The C/C++ build launchers use `tools/build-tests.py` and local cross-compilers,
so they work independently of the host CPU. The installed GCC 14.3.0 tools
produce static Linux ELF binaries. Linux tools live under
`toolchains/aarch64-buildroot-linux-gnu-linux`; Windows-native tools live under
`toolchains/aarch64-buildroot-linux-gnu-windows-x64`. No PATH change or WSL process is needed
for a Windows build. Windows DLL dependencies are included with the tools.

From `c_tests`, run `./mall.sh` on Linux or `mall.bat` in Windows cmd.exe.
GNU and Clang variants are built where the test profile requires both.
Set `CLANGXX` to override the Clang C++ driver. Otherwise the build searches
PATH for `clang++`, with a `clang++-18` fallback on Linux and an LLVM install
directory fallback on Windows. The target sysroot and linker come from the local
GNU toolchain. The existing macOS routes are preserved.

Use `--app e --opt 2` for a small build, `--opt 2` for one optimization
level, or `-j 2` to reduce concurrency. `BUILD_JOBS` sets the default
concurrency (six compiler processes). Compiler failures return nonzero.

The root `runall.sh` / `runall.bat` launch the Python test runner. To check
execution separately from historical text comparisons, use `--no-compare`;
`--suite c --suite assembly` selects the compiler-generated C and assembly
tests. Run in an interactive terminal to include terminal-control tests.
The default profile also includes Rust fixtures; Rust binaries installed
from the WSL build are the same Linux ELF files used on Windows.

## Host builds on Linux and macOS

```sh
./m.sh     # Debug: -O0 -g3, DEBUG defined, assertions enabled
./mr.sh    # Release: -O3, NDEBUG defined
./ms.sh    # Sanitized debug build with ASan and UBSan at -O1
```

Run `./runall.sh` after `./ms.sh` to test with sanitizers.
The sanitized emulator keeps assertions enabled and stops on the first sanitizer error.
Use a compiler with the AddressSanitizer and UndefinedBehaviorSanitizer runtimes.

All three launchers work from any current directory and write the named emulator in
the checkout. Linux sanitizer builds use dynamic linking. Debug and release builds
on Linux link statically by default. Set `STATIC=0` for dynamic linking. macOS uses the selected SDK and normal system linking. The shared
`tools/build-host.py` contains the platform and compiler selection. The shell and batch launchers require Python 3.

On macOS and Linux, native builds and C++ unit-test harnesses prefer `clang++`
when available, falling back to `g++`. An explicit `CXX` takes precedence.

Set `CXX` to a compiler executable (for example `CXX=clang++ ./mr.sh`).
`CPPFLAGS`, `CXXFLAGS`, `LDFLAGS`, and `LDLIBS` accept whitespace-separated
flags; additional quoted compiler arguments may be passed to any launcher.
Use `OUTPUT=/path/to/emulator` to choose another output, or
`CXXFLAGS=-flto ./mr.sh` to enable link-time optimization. `--help` lists the
interface. Old platform/compiler-specific host launchers have been removed;
Windows batch files and guest cross-compilation scripts retain their own roles.

All hosts use `baseline_runall_test.txt.gz` for common output. The runner reads
compiler identity from each sensitive guest binary's ELF `.comment` section and
selects per-test references from `baseline_compilers.json.gz`; it does not query
the host compiler or select by host OS. Mixed guest compiler versions are supported.
The normalized C suite includes references for GCC 11.4.0, 12.2.0, 14.3.0,
14.3.1, and 15.2.0, and Clang 14, 17, 18, 21, and 22. The Ubuntu Clang 14.0.0
and LLVM Clang 22.1.3 binaries were checked against QEMU at each compiler-sensitive
optimization level. The manifest records the validation method and any output
that differs from the common reference.

References correspond to the standard ARM C build options in `tools/build-tests.py`
and each test's optimization level. ELF metadata does not encode all build flags;
custom flags may require new validated references. The JSON report records detected
compiler identities, selected reference compilers, optimization levels, and guest
binary SHA256 hashes. The runner prefers the exact compiler tag, then the uniquely
closest version in the same compiler family and major release. A fallback uses the
same strict output comparison. Missing or ambiguous matches fail explicitly.
The compressed manifest records independently validated artifact hashes. Adding a
version requires checking the same binaries' full output independently (for example
with QEMU), then adding their compiler entry and any necessary output alternative.
A null alternative shares the common block. Do not regenerate references from
emulator output without independent verification.

`ttypes` deliberately invokes signed overflow, so its totals depend on compiler and
optimization; `td` also varies under `-Ofast`. Compiler-selected references compare
these numeric results exactly, without the old `ttypes` exemptions. Raw transcripts
remain intact. The narrow Rust f32 `acos` comparison is unchanged; the current Rust
fixtures record rustc 1.82.0.

`tests/test_vector_reverse.py` checks REV16/REV32/REV64 element reversal and
`tests/test_uqxtn.py` checks unsigned narrowing, preserved lower lanes, aliases,
upper-lane clearing, and sticky FPSR.QC. Both include QEMU and trace coverage.

`python3 -m unittest discover -s tests -p test_integer_decode.py` builds a native
CPU-engine test in both release and debug modes. It checks all 11,328 valid
logical-immediate encodings, 122,880 unsigned bitfield cases (32/64-bit widths,
zero registers, destination aliases, and preserved flags), and unaligned small
copies with destination canaries. The mask and bitfield oracles construct results
bit by bit. It also checks 17,160 scalar CLS, CLZ, RBIT, REV16, REV32, and REV64
cases, including every one-hot bit and its complement, random inputs, register
aliases, and preserved flags. Set `CXX` to select a different host C++ compiler.

Baseline compiler coverage also includes signed/unsigned NEON halving arithmetic,
high-half narrowing adds/subtracts, widening absolute differences and accumulation,
signed widening subtraction, scalar/vector CLS/CLZ, SLI/SRI, TBX, and integer/SIMD
LDNP/STNP pairs. The `...2` forms preserve or select the appropriate register half.
`tests/test_compiler_instructions.py` checks boundary and randomized inputs against
independent integer models and native ARM64, including aliases, upper-lane clearing,
preserved NZCV/FPSR.QC, trace decoding, and ordinary C loops compiled at `-O3`.
`tests/test_nontemporal_pairs.py` covers pair widths, signed offsets, SP bases,
zero registers, base/destination aliases, and unchanged base registers.
