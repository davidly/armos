"""Execute compiler-generated SIMD boundary/aliasing/status checks using the installed ARM toolchain."""
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class SaturatingUnsignedNarrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host = 'windows-x64' if os.name == 'nt' else 'linux'
        suffix = '.exe' if os.name == 'nt' else ''
        target = 'aarch64-buildroot-linux-gnu'
        default = 'aarch64-gcc-14.3.0-macos' if platform.system() == 'Darwin' else target+'-'+host
        prefix = Path(os.environ.get('ARMOS_TOOLCHAIN', str(ROOT/'toolchains'/default)))
        gcc = prefix/'bin'/(target+'-gcc'+suffix)
        cls.emulator = Path(os.environ.get('ARMOS_TEST_EMULATOR', str(ROOT/('armos'+suffix))))
        if not gcc.is_file() or not cls.emulator.is_file():
            raise unittest.SkipTest('Install the local ARM compiler and build armos first')
        cls.temp = tempfile.TemporaryDirectory(prefix='armos-sqxtun-')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.cwd = Path(cls.temp.name)
        source = ['#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\nint main(void) {']
        number = 0
        for bits, groups in ((8, [[-32768,-1,0,1,254,255,256,32767], [0,1,2,3,252,253,254,255]]),
                             (16, [[-2147483648,-1,65535,65536], [0,1,65534,65535]]),
                             (32, [[-9223372036854775808,9223372036854775807], [0,4294967295], [-1,4294967296]])):
            letters = {8:('b','h'),16:('h','s'),32:('s','d')}[bits]
            count = 64//bits
            for values in groups:
                packed = b''.join(v.to_bytes(bits//4,'little',signed=True) for v in values)
                narrow = b''.join(max(0,min((1<<bits)-1,v)).to_bytes(bits//8,'little') for v in values)
                saturated = any(v<0 or v>(1<<bits)-1 for v in values)
                for high in (False, True):
                    for alias in (False, True):
                        for sticky in (False, True):
                            number += 1
                            seed = packed if alias else bytes([0xa5]*16)
                            expected = seed[:8]+narrow if high else narrow+bytes(8)
                            instruction = 'sqxtun'+('2' if high else '')+' v0.'+str(count*(2 if high else 1))+letters[0]+', v'+('0' if alias else '1')+'.'+str(count)+letters[1]
                            def array(data): return ','.join(str(x) for x in data)
                            source.append('{ uint8_t input[16]={'+array(packed)+'}, seed[16]={'+array(seed)+'}, actual[16], expected[16]={'+array(expected)+'};')
                            source.append('uint64_t initial='+str((1<<27) if sticky else 0)+'ULL, status;')
                            source.append('asm volatile("msr fpsr, %x[initial]\\n\\tldr q0, [%[seed]]\\n\\tldr q1, [%[input]]\\n\\t'+instruction+'\\n\\tmrs %x[status], fpsr\\n\\tstr q0, [%[actual]]" : [status]"=&r"(status) : [initial]"r"(initial), [seed]"r"(seed), [input]"r"(input), [actual]"r"(actual) : "v0","v1","memory");')
                            source.append('if (memcmp(actual,expected,16) || ((status>>27)&1)!='+str(int(sticky or saturated))+') { fprintf(stderr,"SQXTUN case '+str(number)+' failed\\n"); return 1; } }')
        # Vector compare-against-zero must treat both zeros as >= 0,
        # propagate false for NaNs, clear unused high lanes, and allow aliases.
        for bits, groups in ((32, [[0,0x80000000], [0xbf800000,0x3f800000],
                                   [0x7f800000,0xff800000], [0x7fc00001,0x7f800001],
                                   [0,0x80000000,0xbf800000,0x7f800000],
                                   [0x7fc00001,0xffc00001,0x7f800001,0xff800000]]),
                             (64, [[0,0x8000000000000000], [0xbff0000000000000,0x3ff0000000000000],
                                   [0x7ff0000000000000,0xfff0000000000000],
                                   [0x7ff8000000000001,0x7ff0000000000001]])):
            for values in groups:
                packed = b''.join(v.to_bytes(bits//8,'little') for v in values)
                expected = b''.join(bytes([255 if struct.unpack('<f' if bits==32 else '<d',v.to_bytes(bits//8,'little'))[0]>=0 else 0])*(bits//8) for v in values)
                packed += bytes(16-len(packed))
                expected += bytes(16-len(expected))
                for alias in (False, True):
                    number += 1
                    instruction = 'fcmge v0.'+str(len(values))+('s' if bits==32 else 'd')+', v'+('0' if alias else '1')+'.'+str(len(values))+('s' if bits==32 else 'd')+', #0.0'
                    source.append('{ uint8_t input[16]={'+array(packed)+'}, actual[16], expected[16]={'+array(expected)+'};')
                    source.append('asm volatile("ldr q0, [%[input]]\\n\\tldr q1, [%[input]]\\n\\t'+instruction+'\\n\\tstr q0, [%[actual]]" : : [input]"r"(input), [actual]"r"(actual) : "v0","v1","memory");')
                    source.append('if (memcmp(actual,expected,16)) { fprintf(stderr,"FCMGE case '+str(number)+' failed\\n"); return 1; } }')
        source.append('puts("SQXTUN regression passed"); return 0; }')
        cls.source = cls.cwd/'sqxtun.c'
        cls.source.write_text('\n'.join(source).replace('\\\\n','\\n').replace('\\\\t','\\t'))
        cls.binary = cls.cwd/'sqxtun.elf'
        subprocess.run([str(gcc),'-O2','-static','-march=armv8-a',str(cls.source),'-o',str(cls.binary)],check=True,capture_output=True)

    def run_checks(self, trace):
        command = [str(self.emulator)] + (['-t'] if trace else []) + [str(self.binary)]
        result = subprocess.run(command,cwd=self.cwd,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('SQXTUN regression passed',result.stdout)
        self.assertNotIn('hard termination',result.stdout.lower())

    def test_boundary_lanes_aliasing_and_cumulative_saturation(self):
        self.run_checks(False)

    def test_instruction_tracing_accepts_all_vector_forms(self):
        self.run_checks(True)

if __name__ == '__main__': unittest.main()
