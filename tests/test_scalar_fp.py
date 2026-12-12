"""Scalar results clear the rest of the register, multiply-add rounds once, and barriers are accepted.

Expected values are from Arm64 hardware."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = '.exe' if os.name == 'nt' else ''

# instruction, operand size, expected low lane as a C expression. v0 = C, v1 = A, v2 = B in every lane
CASES = [
    ('fadd {0}0, {0}1, {0}2', '4.5'), ('fsub {0}0, {0}1, {0}2', '1.5'), ('fmul {0}0, {0}1, {0}2', '4.5'),
    ('fnmul {0}0, {0}1, {0}2', '-4.5'), ('fdiv {0}0, {0}1, {0}2', '2.0'), ('fmax {0}0, {0}1, {0}2', '3.0'),
    ('fmin {0}0, {0}1, {0}2', '1.5'), ('fmaxnm {0}0, {0}1, {0}2', '3.0'), ('fminnm {0}0, {0}1, {0}2', '1.5'),
    ('fabd {0}0, {0}2, {0}1', '1.5'), ('fneg {0}0, {0}1', '-3.0'), ('fabs {0}0, {0}1', '3.0'),
    ('fmov {0}0, {0}1', '3.0'), ('fsqrt {0}0, {0}0', '0.5'), ('frintm {0}0, {0}2', '1.0'), ('frintp {0}0, {0}2', '2.0'),
    ('frinta {0}0, {0}2', '2.0'), ('frintz {0}0, {0}2', '1.0'), ('frinti {0}0, {0}2', '2.0'),
    ('fcsel {0}0, {0}1, {0}2, eq', '3.0'), ('fmadd {0}0, {0}1, {0}2, {0}0', '4.75'), ('fmsub {0}0, {0}1, {0}2, {0}0', '-4.25'),
    ('fmla {0}0, {0}1, v2.{0}[1]', '4.75'), ('fmul {0}0, {0}1, v2.{0}[1]', '4.5'), ('fmulx {0}0, {0}1, v2.{0}[1]', '4.5'),
    ('scvtf {0}0, {1}5', '7.0'), ('ucvtf {0}0, {1}5', '7.0'), ('fmov {0}6, {1}5\\n scvtf {0}0, {0}6', '7.0'),
    ('fmov {0}6, {1}5\\n ucvtf {0}0, {0}6', '7.0'), ('faddp {0}0, v1.2{0}', '6.0'), ('fmaxp {0}0, v1.2{0}', '3.0'),
]
VECTORS = [('fadd', '4.5f'), ('fsub', '1.5f'), ('fmul', '4.5f'), ('fdiv', '2.0f'), ('fmla', '4.75f'), ('fmls', '-4.25f')]


def source():
    lines = ['#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\nint failed;',
             'static void check( const char * name, const void * actual, const void * expected )',
             '{ if ( memcmp( actual, expected, 16 ) ) { printf( "failed: %s\\n", name ); failed++; } }', 'int main( void ) {']

    def case(instruction, ctype, lanes, expected):
        lines.append('{ %s in[3][%d], out[%d], want[%d] = { %s };' % (ctype, lanes, lanes, lanes, expected))
        lines.append('for ( int i = 0; i < %d; i++ ) { in[0][i] = 0.25; in[1][i] = 3.0; in[2][i] = 1.5; }' % lanes)
        lines.append('asm volatile( "ldp q0, q1, [%%0]\\n ldr q2, [%%0, #32]\\n mov x5, #7\\n cmp xzr, xzr\\n %s\\n str q0, [%%1]" : : '
                     '"r"( in ), "r"( out ) : "v0", "v1", "v2", "v6", "x5", "cc", "memory" );' % instruction)
        lines.append('check( "%s", out, want ); }' % instruction.replace('\\n', ';'))

    for instruction, expected in CASES:
        case(instruction.format('d', 'x'), 'double', 2, expected)
        case(instruction.format('s', 'w'), 'float', 4, expected)
    for name, expected in VECTORS:
        case(name + ' v0.2s, v1.2s, v2.2s', 'float', 4, expected + ',' + expected)
    lines.append(r'''
    uint64_t shift[ 2 ] = { 0x8000000000000100, ~0ull }, shifted[ 2 ] = { 0xff80000000000001, 0 };
    asm volatile( "ldr q0, [%0]\n sshr d0, d0, #8\n str q0, [%0]" : : "r"( shift ) : "v0", "memory" );
    check( "sshr", shift, shifted );
    double zero[ 2 ] = { 0.0, 5.0 }, two[ 2 ] = { -2.0, 0.0 }, infinity[ 2 ] = { 1.0, -INFINITY };
    asm volatile( "ldr q0, [%0]\n ldr q1, [%1]\n fmulx d0, d0, v1.d[1]\n str q0, [%0]" : : "r"( zero ), "r"( infinity ) : "v0", "v1", "memory" );
    check( "fmulx", zero, two );
    volatile double a = 1.0 + 0x1p-27, b = 1.0 + 0x1p-27, c = - ( 1.0 + 0x1p-26 ), d;
    d = __builtin_fma( a, b, c );
    if ( 0x1p-54 != d ) { printf( "failed: fused multiply-add double %a\n", d ); failed++; }
    volatile float e = 1.0f + 0x1p-12f, f = 1e-30f, g;
    g = __builtin_fmaf( e, e, f );
    if ( 0x1.002002p0f != g ) { printf( "failed: fused multiply-add float %a\n", g ); failed++; }
    asm volatile( "isb\n dsb ish\n dmb ish" );
    puts( failed ? "scalar checks failed" : "scalar checks passed" ); return failed; }''')
    return '\n'.join(lines)


class ScalarFloatingPointTests(unittest.TestCase):
    def test_results_and_upper_lanes(self):
        emulator = ROOT/('armos' + SUFFIX)
        compilers = sorted((ROOT/'toolchains').glob('*/bin/aarch64-buildroot-linux-gnu-gcc' + SUFFIX))
        if not compilers or not emulator.is_file():
            self.skipTest('Install the local cross-compiler and build armos first')
        with tempfile.TemporaryDirectory(prefix='armos-scalar-') as directory:
            path, binary = Path(directory)/'scalar.c', Path(directory)/'scalar.elf'
            path.write_text(source())
            built = None
            for compiler in compilers:  # toolchains for other hosts may be installed too
                try:
                    built = subprocess.run([str(compiler), '-O1', '-static', '-ffp-contract=off', str(path), '-o', str(binary), '-lm'],
                                           capture_output=True, text=True)
                    break
                except OSError:
                    continue
            if built is None:
                self.skipTest('No cross-compiler in toolchains runs on this machine')
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            for options in ([], ['-t', '-i']):
                result = subprocess.run([str(emulator)] + options + [str(binary)], cwd=directory, capture_output=True, text=True, timeout=60)
                self.assertIn('scalar checks passed', result.stdout)


if __name__ == '__main__':
    unittest.main()
