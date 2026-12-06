"""Scalar DUP must select every source lane and clear the rest of its destination."""
import os
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class ScalarDupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target='aarch64-buildroot-linux-gnu'
        prefixes=([Path(os.environ['ARMOS_TOOLCHAIN'])] if 'ARMOS_TOOLCHAIN' in os.environ else [])+[
            ROOT/'toolchains'/('aarch64-gcc-14.3.0-macos' if platform.system()=='Darwin' else target+'-linux')]
        cls.compiler=next((p/'bin'/(target+'-gcc') for p in prefixes if (p/'bin'/(target+'-gcc')).is_file()),None)
        cls.emulator=Path(os.environ.get('ARMOS_TEST_EMULATOR',str(ROOT/'armos')))
        if cls.compiler is None or not cls.emulator.is_file():raise unittest.SkipTest('Build armos and install its ARM test toolchain')
        cls.temp=tempfile.TemporaryDirectory(prefix='armos-scalar-dup-');cls.addClassCleanup(cls.temp.cleanup)
        cls.cwd=Path(cls.temp.name)
        source=['#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\nint main(void){']
        packed=bytes(range(0x81,0x91));seed=bytes([0xa5]*16)
        array=lambda b:','.join(map(str,b))
        count=0
        for width,letter in [(1,'b'),(2,'h'),(4,'s'),(8,'d')]:
            for lane in range(16//width):
                for alias in [False,True]:
                    expected=packed[lane*width:(lane+1)*width]+bytes(16-width)
                    instruction='dup '+letter+'0, v'+('0' if alias else '1')+'.'+letter+'['+str(lane)+']'
                    source.append('{uint8_t input[16]={'+array(packed)+'},seed[16]={'+array(packed if alias else seed)+'},out[16],expected[16]={'+array(expected)+'};')
                    source.append('asm volatile("ldr q0, [%[seed]]\\n\\tldr q1, [%[input]]\\n\\t'+instruction+'\\n\\tstr q0, [%[out]]" :: [seed]"r"(seed),[input]"r"(input),[out]"r"(out):"v0","v1","memory");')
                    source.append('if(memcmp(out,expected,16)){fprintf(stderr,"'+instruction+' failed\\n");return 1;}}')
                    count+=1
        source.append('puts("scalar DUP: '+str(count)+' cases passed");return 0;}')
        p=cls.cwd/'dup.c';p.write_text('\n'.join(source));cls.binary=cls.cwd/'dup.elf'
        subprocess.run([str(cls.compiler),'-O2','-static',str(p),'-o',str(cls.binary)],check=True,capture_output=True)

    def check(self, command):
        p=subprocess.run(command+[str(self.binary)],cwd=self.cwd,capture_output=True,text=True,timeout=60)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('scalar DUP: 60 cases passed',p.stdout)

    def test_every_lane_aliasing_and_destination_clearing(self):
        self.check([str(self.emulator)])

    def test_trace_decoder(self):
        self.check([str(self.emulator),'-t','-i'])
        trace=(self.cwd/'armos.log').read_text()
        for letter,lanes in [('B',16),('H',8),('S',4),('D',2)]:
            for lane in range(lanes):
                for register in (0,1):
                    decoded='dup '+letter+'0, v'+str(register)+'.'+letter+'['+str(lane)+']'
                    self.assertTrue(decoded in trace,'missing decoded instruction: '+decoded)

    def test_qemu_reference(self):
        if not shutil.which('qemu-aarch64'):self.skipTest('qemu-aarch64 is not installed')
        self.check(['qemu-aarch64'])

if __name__=='__main__':unittest.main()
