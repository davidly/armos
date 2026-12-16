"""Baseline integer/SIMD forms used by compiler vectorizers, checked against hardware."""
import json
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
LETTERS = {8: 'b', 16: 'h', 32: 's', 64: 'd'}


def arrangement(bits, width):
    return str(bits // width) + LETTERS[width]


def forms():
    result = []

    def add(kind, name, width, bits=128, **options):
        for dest in (0, 1, 2) if kind not in ('cls', 'insert', 'count') else (0, 1):
            result.append(dict(kind=kind, name=name, width=width, bits=bits, dest=dest, **options))

    for width in (8, 16, 32):
        for bits in (64, 128):
            for name in ('shadd', 'shsub', 'uhsub', 'srhadd', 'urhadd', 'uhadd'):
                add('halving', name, width, bits)
            add('cls', 'cls', width, bits)
            add('cls', 'clz', width, bits)
        for upper in (False, True):
            add('wide', 'saddw2' if upper else 'saddw', width, upper=upper)
            for name in ('addhn', 'raddhn', 'subhn', 'rsubhn'):
                add('narrow', name + ('2' if upper else ''), width, upper=upper)
            for name in ('sabdl', 'uabdl', 'sabal', 'uabal', 'ssubl'):
                add('long', name + ('2' if upper else ''), width, upper=upper)
    for width in (8, 16, 32, 64):
        for bits in ((64, 128) if width != 64 else (128,)):
            for name in ('sli', 'sri'):
                for shift in ((0, 1, width - 1) if name == 'sli' else (1, width - 1, width)):
                    add('insert', name, width, bits, shift=shift, scalar=False)
    for name in ('sli', 'sri'):
        for shift in ((0, 1, 63) if name == 'sli' else (1, 63, 64)):
            add('insert', name, 64, 64, shift=shift, scalar=True)
    for name in ('tbl', 'tbx'):
        for bits in (64, 128):
            for length in range(1, 5):
                for base in (1, 31):  # Include a table that wraps from V31 to V0.
                    for dest in (0, base, 5):
                        result.append(dict(kind='table', name=name, width=8, bits=bits,
                                           dest=dest, length=length, base=base))
    for bits in (64, 128):
        add('count', 'cnt', 8, bits)
    for width in (32, 64):
        for dest, source in ((0, 1), (1, 1), (31, 1), (0, 31)):
            result.append(dict(kind='scalar', name='cls', width=width, dest=dest, source=source))
    # immh == 0 selects modified immediates, not the nearby SLI/SRI encodings.
    for name in ('movi', 'mvni'):
        for bits in (64, 128):
            for shift in (0, 8, 16, 24):
                for dest in (0, 1):
                    result.append(dict(kind='immediate', name=name, width=32, bits=bits,
                                       shift=shift, dest=dest))
    return result


def instruction(form):
    kind, name, width, dest = (form[k] for k in ('kind', 'name', 'width', 'dest'))
    if kind == 'scalar':
        reg = 'w' if width == 32 else 'x'
        operand = lambda n: reg + ('zr' if n == 31 else str(n))
        return f'{name} {operand(dest)}, {operand(form["source"])}'
    if kind == 'immediate':
        return f'{name} v{dest}.{arrangement(form["bits"], width)}, #18, lsl #{form["shift"]}'
    if kind == 'table':
        table = ', '.join(f'v{(form["base"] + i) % 32}.16b' for i in range(form['length']))
        return f'{name} v{dest}.{arrangement(form["bits"], 8)}, {{{table}}}, v5.{arrangement(form["bits"], 8)}'
    if kind == 'insert' and form['scalar']:
        return f'{name} d{dest}, d1, #{form["shift"]}'
    output = arrangement(form['bits'], width)
    source = output
    if kind == 'narrow':
        output = arrangement(128 if form['upper'] else 64, width)
        source = arrangement(128, width * 2)
    elif kind in ('long', 'wide'):
        output = arrangement(128, width * 2)
        source = arrangement(128 if form['upper'] else 64, width)
    left = output if kind == 'wide' else source
    text = f'{name} v{dest}.{output}, v1.{left}'
    if kind == 'insert':
        return text + f', #{form["shift"]}'
    return text if kind in ('cls', 'count') else text + f', v2.{source}'


def lane(data, width, index, signed=False):
    return int.from_bytes(data[index * width // 8:(index + 1) * width // 8], 'little', signed=signed)


def expected(form, inputs):
    registers = {i: inputs[i * 16:(i + 1) * 16] for i in range(6)}
    registers[31] = inputs[96:112]
    kind, width, dest = form['kind'], form['width'], form['dest']
    if kind == 'immediate':
        value = 18 << form['shift']
        if form['name'] == 'mvni':
            value ^= 0xffffffff
        return value.to_bytes(4, 'little') * (form['bits'] // 32) + bytes(16 - form['bits'] // 8)
    if kind == 'scalar':
        value = 0 if form['source'] == 31 else lane(registers[1], width, 0)
        sign = value >> (width - 1)
        count = 0
        for bit in range(width - 2, -1, -1):
            if (value >> bit) & 1 != sign:
                break
            count += 1
        return (0 if dest == 31 else count).to_bytes(8, 'little') + bytes(8)
    if kind == 'table':
        table = b''.join(registers[(form['base'] + i) % 32] for i in range(form['length']))
        out = bytearray(16)
        for i, index in enumerate(registers[5][:form['bits'] // 8]):
            out[i] = table[index] if index < len(table) else registers[dest][i] if form['name'] == 'tbx' else 0
        return bytes(out)
    a, b, old = registers[1], registers[2], registers[dest]
    out = bytearray(old if kind == 'narrow' and form['upper'] else bytes(16))
    count = 64 // width if kind in ('narrow', 'long', 'wide') else form['bits'] // width
    for i in range(count):
        output_width, output_lane = width, i
        if kind == 'halving':
            signed = form['name'].startswith('s')
            left, right = lane(a, width, i, signed), lane(b, width, i, signed)
            value = left - right if 'sub' in form['name'] else left + right
            value = (value + ('rhadd' in form['name'])) // 2
        elif kind == 'narrow':
            left, right = lane(a, width * 2, i), lane(b, width * 2, i)
            value = left - right if 'sub' in form['name'] else left + right
            value += (1 << (width - 1)) if form['name'].startswith('r') else 0
            value = (value % (1 << (width * 2))) // (1 << width)
            output_lane += count if form['upper'] else 0
        elif kind == 'wide':
            output_width = width * 2
            source_lane = i + (count if form['upper'] else 0)
            value = lane(a, output_width, i) + lane(b, width, source_lane, signed=True)
        elif kind == 'long':
            source_lane = i + (count if form['upper'] else 0)
            signed = form['name'].startswith('s')
            difference = lane(a, width, source_lane, signed) - lane(b, width, source_lane, signed)
            value = difference if form['name'].startswith('ssubl') else abs(difference)
            output_width = width * 2
            if 'abal' in form['name']:
                value += lane(old, output_width, i)
        elif kind == 'count':
            value = bin(lane(a, 8, i)).count('1')
        elif kind == 'cls':
            value = lane(a, width, i)
            sign = 0 if form["name"] == "clz" else value >> (width - 1)
            count_sign = 0
            first = width - 1 if form["name"] == "clz" else width - 2
            for bit in range(first, -1, -1):
                if (value >> bit) & 1 != sign:
                    break
                count_sign += 1
            value = count_sign
        else:
            source, previous, shift = lane(a, width, i), lane(old, width, i), form['shift']
            # Model insertion one bit at a time, independently of the decoder's masks.
            value = 0
            for bit in range(width):
                from_bit = bit - shift if form['name'] == 'sli' else bit + shift
                chosen = (source >> from_bit) & 1 if 0 <= from_bit < width else (previous >> bit) & 1
                value |= chosen << bit
        value %= 1 << output_width
        start = output_lane * output_width // 8
        out[start:start + output_width // 8] = value.to_bytes(output_width // 8, 'little')
    return bytes(out)


def write_cases(path, descriptions, samples):
    rng = random.Random(0xA64)
    records = []
    for index, form in enumerate(descriptions):
        width = form['width'] * (2 if form['kind'] == 'narrow' else 1)
        values = [0, 1, (1 << width) - 1, 1 << (width - 1), (1 << (width - 1)) - 1,
                  (1 << (width - 1)) + 1, (1 << width) - 2, 2]
        for sample in range(samples):
            data = bytearray(rng.getrandbits(8) for _ in range(112))
            if sample < len(values):
                for reg in range(7):
                    for element in range(128 // width):
                        value = values[(sample + reg + element) % len(values)]
                        start = reg * 16 + element * width // 8
                        data[start:start + width // 8] = value.to_bytes(width // 8, 'little')
            if form['kind'] == 'table':
                indices = [0, 15, 16, 31, 32, 47, 48, 63, 64, 127, 128, 255, 1, 14, 62, 254]
                data[80:96] = bytes(indices[sample % 16:] + indices[:sample % 16])
            records.append(struct.pack('<I', index) + data + expected(form, data))
    path.write_bytes(struct.pack('<I', len(records)) + b''.join(records))
    return len(records)


def function_source(index, form):
    loads = 'ldp q0, q1, [%[in]]\nldp q2, q3, [%[in], #32]\nldp q4, q5, [%[in], #64]\nldr q31, [%[in], #96]\n'
    store = f'str q{form["dest"]}, [%[out]]'
    gpr = ''
    clobbers = '"v0", "v1", "v2", "v3", "v4", "v5", "v31"'
    if form['kind'] == 'scalar':
        gpr = 'ldr x0, [%[in]]\nldr x1, [%[in], #16]\n'
        store = 'str ' + ('xzr' if form['dest'] == 31 else 'x' + str(form['dest'])) + ', [%[out]]'
        clobbers += ', "x0", "x1"'
    asm = loads + gpr + 'msr nzcv, %[nzcv]\nmsr fpsr, %[fpsr]\n' + instruction(form) + '\n' + store + '\nmrs %[flags], nzcv\nmrs %[status], fpsr'
    return f'''static int op{index}(const unsigned char *input, unsigned char *out) {{
    uint64_t flags, status;
    __asm__ volatile({json.dumps(asm)}
        : [flags]"=&r"(flags), [status]"=&r"(status)
        : [in]"r"(input), [out]"r"(out), [nzcv]"r"(UINT64_C(0xa0000000)), [fpsr]"r"(UINT64_C(0x08000000))
        : {clobbers}, "cc", "memory");
    /* FPSR.QC is the floating-point status bit currently modeled by armos. */
    return flags == UINT64_C(0xa0000000) && status == UINT64_C(0x08000000);
}}'''


def program_source(descriptions):
    return '\n'.join([
        '#include <stdint.h>\n#include <stdio.h>\n#include <string.h>',
        *(function_source(i, form) for i, form in enumerate(descriptions)),
        'static int (*ops[])(const unsigned char *, unsigned char *) = {' + ','.join('op' + str(i) for i in range(len(descriptions))) + '};',
        'static const char *names[] = {' + ','.join('"' + instruction(form) + '"' for form in descriptions) + '};',
        r'''int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    uint32_t count, index;
    if (!f || fread(&count, 4, 1, f) != 1) return 2;
    for (uint32_t i = 0; i < count; i++) {
        unsigned char input[112], want[16], out[16] = {0};
        if (fread(&index, 4, 1, f) != 1 || index >= sizeof(ops)/sizeof(*ops) ||
            fread(input, 112, 1, f) != 1 || fread(want, 16, 1, f) != 1) return 2;
        if (!ops[index](input, out) || memcmp(want, out, 16)) {
            fprintf(stderr, "case %u: %s failed\n", i, names[index]);
            for (unsigned j = 0; j < 16; j++) fprintf(stderr, "%02x", out[j]);
            fputs(" actual\n", stderr);
            for (unsigned j = 0; j < 16; j++) fprintf(stderr, "%02x", want[j]);
            fputs(" expected\n", stderr);
            return 1;
        }
    }
    fclose(f);
    printf("compiler instructions: %u cases passed\n", count);
    return 0;
}'''])


class CompilerInstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = 'aarch64-buildroot-linux-gnu'
        default = 'aarch64-gcc-14.3.0-macos' if platform.system() == 'Darwin' else target + '-linux'
        prefix = Path(os.environ.get('ARMOS_TOOLCHAIN', str(ROOT / 'toolchains' / default)))
        cls.compiler = prefix / 'bin' / (target + '-gcc')
        cls.emulator = Path(os.environ.get('ARMOS_TEST_EMULATOR', str(ROOT / 'armos')))
        if not cls.compiler.is_file() or not cls.emulator.is_file():
            raise unittest.SkipTest('Install the ARM test compiler and build armos')
        cls.temp = tempfile.TemporaryDirectory(prefix='armos-compiler-instructions-')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.descriptions = forms()
        cls.source = cls.work / 'instructions.c'
        cls.source.write_text(program_source(cls.descriptions))
        cls.cases = cls.work / 'cases.bin'
        cls.count = write_cases(cls.cases, cls.descriptions, 40)
        cls.trace_cases = cls.work / 'trace-cases.bin'
        cls.trace_count = write_cases(cls.trace_cases, cls.descriptions, 1)
        cls.binary = cls.work / 'instructions.elf'
        result = subprocess.run([str(cls.compiler), '-O2', '-static', str(cls.source), '-o', str(cls.binary)],
                                capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def check(self, command, cases, count):
        result = subprocess.run(command + [str(cases)], cwd=self.work, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, f'compiler instructions: {count} cases passed\n')

    def test_boundaries_random_inputs_aliasing_and_preserved_flags(self):
        self.check([str(self.emulator), str(self.binary)], self.cases, self.count)

    def test_trace_decoder(self):
        self.check([str(self.emulator), '-t', '-i', str(self.binary)], self.trace_cases, self.trace_count)
        trace = (self.work / 'armos.log').read_text()
        normalized = ''.join(trace.lower().split())
        for form in self.descriptions:
            if form['kind'] != 'immediate':  # Existing immediate traces print hexadecimal constants.
                self.assertIn(''.join(instruction(form).lower().split()), normalized)

    def test_native_arm64_reference(self):
        if platform.machine().lower() not in ('arm64', 'aarch64') or not shutil.which('cc'):
            self.skipTest('Native ARM64 compiler and processor are required')
        native = self.work / 'native'
        result = subprocess.run(['cc', '-O2', str(self.source), '-o', str(native)],
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.check([str(native)], self.cases, self.count)

    def test_compiler_generated_vector_loops(self):
        if platform.machine().lower() not in ('arm64', 'aarch64') or not shutil.which('cc'):
            self.skipTest('Native ARM64 compiler and processor are required')
        source = ROOT / 'tests' / 'compiler_integer.c'
        guest, native = self.work / 'loops.elf', self.work / 'loops-native'
        result = subprocess.run(['cc', '-O3', str(source), '-o', str(native)],
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        reference = subprocess.run([str(native)], capture_output=True, text=True, timeout=60)
        self.assertEqual(reference.returncode, 0, reference.stdout + reference.stderr)
        compilers = [str(self.compiler)]
        if platform.system() == 'Linux':
            compilers += [compiler for compiler in ('cc', 'clang') if shutil.which(compiler)]
        for compiler in compilers:
            with self.subTest(compiler=compiler):
                result = subprocess.run([compiler, '-O3', '-static', str(source), '-o', str(guest)],
                                        capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                result = subprocess.run([str(self.emulator), str(guest)], capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(result.stdout, reference.stdout)


if __name__ == '__main__':
    unittest.main()
