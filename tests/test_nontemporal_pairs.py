"""LDNP/STNP cover ordinary pair semantics without a base-register writeback."""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def source():
    lines = ['#include <stdint.h>\n#include <stdio.h>\n#include <string.h>',
             'int main(int argc, char **argv) { (void)argv; unsigned cases = 0;',
             '_Alignas(16) unsigned char memory[4096], want[4096], seed[32], out[32], expected[32];']
    for vector, width, prefix in [(False, 4, 'w'), (False, 8, 'x'),
                                   (True, 4, 's'), (True, 8, 'd'), (True, 16, 'q')]:
        for immediate in (-64, -1, 0, 1, 63):
            offset = immediate * width
            for load in (False, True):
                modes = [(0, 1, 'x3'), (31, 0, 'x3'), (0, 1, 'sp')] if vector else [
                    (0, 1, 'x3'), (31, 1, 'x3'), (0, 31, 'x3'), (0, 1, 'sp')]
                if load and not vector:
                    modes += [(0, 1, 'x0'), (0, 1, 'x1')]
                for mode, (first, second, base) in enumerate(modes):
                    op = 'ldnp' if load else 'stnp'
                    reg = lambda n: prefix + ('zr' if n == 31 and not vector else str(n))
                    instruction = f'{op} {reg(first)}, {reg(second)}, [{base}, #{offset}]'
                    lines.append(f'if (argc == 1 || ({immediate} == 0 && {mode} == 0)) {{')
                    lines.append('for (unsigned round = 0; round < (argc == 1 ? 4u : 1u); round++) {')
                    lines.append('for (unsigned i = 0; i < 4096; i++) memory[i] = want[i] = (unsigned char)(i*37 + round*53);')
                    lines.append('for (unsigned i = 0; i < 32; i++) seed[i] = (unsigned char)(i*19 + round*31);')
                    lines.append('memset(out,0,sizeof(out)); memset(expected,0,sizeof(expected));')
                    if load:
                        if vector or first != 31:
                            lines.append(f'memcpy(expected, want + {2048 + offset}, {width});')
                        if vector or second != 31:
                            lines.append(f'memcpy(expected + 16, want + {2048 + offset + width}, {width});')
                    elif vector:
                        lines.append(f'memcpy(want + {2048 + offset}, seed, {width});')
                        lines.append(f'memcpy(want + {2048 + offset + width}, seed + 16, {width});')
                    else:
                        for register, address in ((first, 2048 + offset), (second, 2048 + offset + width)):
                            if register == 31:
                                lines.append(f'memset(want + {address}, 0, {width});')
                            else:
                                lines.append(f'memcpy(want + {address}, seed + {register * 8}, {width});')
                    asm = 'ldp x0, x1, [%[seed]]\n'
                    if vector:
                        asm += f'ldr q{first}, [%[seed]]\nldr q{second}, [%[seed], #16]\n'
                    asm += 'mov x3, %[base]\n'
                    if base == 'sp':
                        asm += 'mov x16, sp\nmov sp, x3\n'
                    elif base != 'x3':
                        asm += f'mov {base}, x3\n'
                    asm += 'msr nzcv, %[nzcv]\n' + instruction + '\n'
                    # A base that is also a load destination legitimately changes as a result of the load.
                    if base in ('x3', 'sp'):
                        asm += f'mov %[after], {base}\n'
                    else:
                        asm += 'mov %[after], %[base]\n'
                    if base == 'sp':
                        asm += 'mov sp, x16\n'
                    if load:
                        if vector:
                            asm += f'str q{first}, [%[out]]\nstr q{second}, [%[out], #16]\n'
                        else:
                            first_out = 'xzr' if first == 31 else f'x{first}'
                            second_out = 'xzr' if second == 31 else f'x{second}'
                            asm += f'str {first_out}, [%[out]]\nstr {second_out}, [%[out], #16]\n'
                    asm += 'mrs %[flags], nzcv'
                    lines.append('uint64_t flags, after;')
                    lines.append('__asm__ volatile(' + json.dumps(asm) +
                                 ' : [flags]"=&r"(flags), [after]"=&r"(after)' +
                                 ' : [base]"r"(memory+2048), [seed]"r"(seed), [out]"r"(out), [nzcv]"r"(UINT64_C(0xa0000000))' +
                                 ' : "x0", "x1", "x3", "x16", "v0", "v1", "v31", "cc", "memory");')
                    check_output = ' || memcmp(out,expected,32)' if load else ''
                    lines.append('if (flags != UINT64_C(0xa0000000) || after != (uintptr_t)(memory+2048) || memcmp(memory,want,4096)' +
                                 check_output + ') { fprintf(stderr, "' + instruction + ' failed\\n"); return 1; }')
                    lines.append('cases++; }}')
    lines.append('printf("non-temporal pairs: %u cases passed\\n", cases); return 0; }')
    return '\n'.join(lines)


class NonTemporalPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = 'aarch64-buildroot-linux-gnu'
        default = 'aarch64-gcc-14.3.0-macos' if platform.system() == 'Darwin' else target + '-linux'
        prefix = Path(os.environ.get('ARMOS_TOOLCHAIN', str(ROOT / 'toolchains' / default)))
        cls.compiler = prefix / 'bin' / (target + '-gcc')
        cls.emulator = Path(os.environ.get('ARMOS_TEST_EMULATOR', str(ROOT / 'armos')))
        if not cls.compiler.is_file() or not cls.emulator.is_file():
            raise unittest.SkipTest('Install the ARM test compiler and build armos')
        cls.temp = tempfile.TemporaryDirectory(prefix='armos-nontemporal-')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.source = cls.work / 'pairs.c'
        cls.source.write_text(source())
        cls.binary = cls.work / 'pairs.elf'
        result = subprocess.run([str(cls.compiler), '-O2', '-static', str(cls.source), '-o', str(cls.binary)],
                                capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def check(self, command, trace=False):
        result = subprocess.run(command + (['trace'] if trace else []), cwd=self.work,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, f'non-temporal pairs: {10 if trace else 760} cases passed\n')

    def test_sizes_offsets_sp_aliasing_and_zero_register(self):
        self.check([str(self.emulator), str(self.binary)])

    def test_trace_decoder(self):
        self.check([str(self.emulator), '-t', '-i', str(self.binary)], trace=True)
        trace = (self.work / 'armos.log').read_text()
        for op in ('ldnp', 'stnp'):
            for reg in ('w0', 'x0', 's0', 'd0', 'q0'):
                self.assertIn(op + ' ' + reg, trace)

    def test_native_arm64_reference(self):
        if platform.machine().lower() not in ('arm64', 'aarch64') or not shutil.which('cc'):
            self.skipTest('Native ARM64 compiler and processor are required')
        native = self.work / 'native'
        result = subprocess.run(['cc', '-O2', str(self.source), '-o', str(native)],
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.check([str(native)])


if __name__ == '__main__':
    unittest.main()
