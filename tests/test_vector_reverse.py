"""REV16/32/64 reverse elements within containers, never bytes within an element."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class VectorReverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target='aarch64-buildroot-linux-gnu'
        prefix=Path(os.environ.get('ARMOS_TOOLCHAIN',str(ROOT/'toolchains'/('aarch64-gcc-14.3.0-macos' if platform.system()=='Darwin' else target+'-linux'))))
        compiler=prefix/'bin'/(target+'-gcc')
        cls.emulator=Path(os.environ.get('ARM_REV_EMULATOR',str(ROOT/'armos')))
        if not compiler.is_file() or not cls.emulator.is_file():raise unittest.SkipTest('Install the ARM test compiler and build armos')
        cls.temp=tempfile.TemporaryDirectory(prefix='arm-vector-reverse-');cls.addClassCleanup(cls.temp.cleanup);cls.cwd=Path(cls.temp.name)
        lines=['#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\nint main(void){'];packed=bytes(range(0x81,0x91));array=lambda x:','.join(map(str,x));cases=0
        for container in (2,4,8):
            for element in (1,2,4):
                if element>=container:continue
                for size in (8,16):
                    expected=b''.join(b''.join(reversed([packed[i+j:i+j+element] for j in range(0,container,element)])) for i in range(0,size,container))+bytes(16-size)
                    for alias in (False,True):
                        cases+=1;form=str(size//element)+{1:'b',2:'h',4:'s'}[element]
                        instruction='rev'+str(container*8)+' v0.'+form+', v'+('0' if alias else '1')+'.'+form
                        lines.append('{uint8_t input[16]={'+array(packed)+'},seed[16]={'+array(packed if alias else bytes([0xa5]*16))+'},actual[16],expected[16]={'+array(expected)+'};')
                        lines.append('asm volatile("ldr q0, [%[seed]]\\n\\tldr q1, [%[input]]\\n\\t'+instruction+'\\n\\tstr q0, [%[out]]" :: [seed]"r"(seed),[input]"r"(input),[out]"r"(actual):"v0","v1","memory");')
                        lines.append('if(memcmp(actual,expected,16)){fprintf(stderr,"'+instruction+' failed\\n");return 1;}}')
        lines.append('puts("vector reversals: '+str(cases)+' cases passed");return 0;}');cls.cases=cases
        p=cls.cwd/'rev.c';p.write_text('\n'.join(lines));cls.binary=cls.cwd/'rev.elf'
        subprocess.run([str(compiler),'-O2','-static',str(p),'-o',str(cls.binary)],capture_output=True,check=True)

    def check(self,command):
        p=subprocess.run(command+[str(self.binary)],cwd=self.cwd,capture_output=True,text=True,timeout=60)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('vector reversals: '+str(self.cases)+' cases passed',p.stdout)

    def test_element_widths_aliasing_and_clearing(self):self.check([str(self.emulator)])
    def test_trace_decoder(self):self.check([str(self.emulator),'-t','-i'])
    def test_qemu_reference(self):
        if not shutil.which('qemu-aarch64'):self.skipTest('qemu-aarch64 is not installed')
        self.check(['qemu-aarch64'])

if __name__=='__main__':unittest.main()
