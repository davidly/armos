"""UQXTN{2} must preserve lower lanes and maintain cumulative saturation status."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class UnsignedNarrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target='aarch64-buildroot-linux-gnu'
        prefix=Path(os.environ.get('ARMOS_TOOLCHAIN',str(ROOT/'toolchains'/('aarch64-gcc-14.3.0-macos' if platform.system()=='Darwin' else target+'-linux'))))
        compiler=prefix/'bin'/(target+'-gcc');cls.emulator=Path(os.environ.get('ARM_NARROW_EMULATOR',str(ROOT/'armos')))
        if not compiler.is_file() or not cls.emulator.is_file():raise unittest.SkipTest('Install the ARM test compiler and build armos')
        cls.temp=tempfile.TemporaryDirectory(prefix='arm-uqxtn-');cls.addClassCleanup(cls.temp.cleanup);cls.cwd=Path(cls.temp.name)
        lines=['#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\nint main(void){'];array=lambda b:','.join(map(str,b));cases=0
        groups={8:[[0,1,254,255,256,257,32768,65535],list(range(8))],16:[[0,65535,65536,4294967295],[1,2,65533,65534]],32:[[0,4294967295],[4294967296,18446744073709551615],[1,4294967294]]}
        for bits,sets in groups.items():
            small,large={8:('b','h'),16:('h','s'),32:('s','d')}[bits];n=64//bits;limit=(1<<bits)-1
            for values in sets:
                packed=b''.join(v.to_bytes(bits//4,'little') for v in values);narrow=b''.join(min(v,limit).to_bytes(bits//8,'little') for v in values);sat=any(v>limit for v in values)
                for high in (False,True):
                    for alias in (False,True):
                        seed=packed if alias else bytes([0xa5]*16);expected=seed[:8]+narrow if high else narrow+bytes(8)
                        instruction='uqxtn'+('2' if high else '')+' v0.'+str(n*(2 if high else 1))+small+', v'+('0' if alias else '1')+'.'+str(n)+large
                        for sticky in (False,True):
                            cases+=1;initial=(1<<27) if sticky else 0;expected_status=(1<<27) if sticky or sat else 0
                            lines.append('{uint8_t input[16]={'+array(packed)+'},seed[16]={'+array(seed)+'},actual[16],expected[16]={'+array(expected)+'};uint64_t status,initial='+str(initial)+'ULL;')
                            lines.append('asm volatile("msr fpsr, %x[initial]\\n\\tldr q0, [%[seed]]\\n\\tldr q1, [%[input]]\\n\\t'+instruction+'\\n\\tmrs %x[status], fpsr\\n\\tstr q0, [%[out]]" : [status]"=&r"(status) : [initial]"r"(initial),[seed]"r"(seed),[input]"r"(input),[out]"r"(actual):"v0","v1","memory");')
                            lines.append('if(memcmp(actual,expected,16)||status!='+str(expected_status)+'ULL){fprintf(stderr,"'+instruction+' case '+str(cases)+' failed\\n");return 1;}}')
        lines.append('puts("unsigned narrowing: '+str(cases)+' cases passed");return 0;}');cls.cases=cases
        p=cls.cwd/'uqxtn.c';p.write_text('\n'.join(lines));cls.binary=cls.cwd/'uqxtn.elf';subprocess.run([str(compiler),'-O2','-static',str(p),'-o',str(cls.binary)],capture_output=True,check=True)

    def check(self,command):
        p=subprocess.run(command+[str(self.binary)],cwd=self.cwd,capture_output=True,text=True,timeout=60)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr);self.assertIn('unsigned narrowing: '+str(self.cases)+' cases passed',p.stdout)
    def test_all_widths_aliasing_preservation_and_qc(self):self.check([str(self.emulator)])
    def test_trace_decoder(self):self.check([str(self.emulator),'-t','-i'])
    def test_qemu_reference(self):
        if not shutil.which('qemu-aarch64'):self.skipTest('qemu-aarch64 is not installed')
        self.check(['qemu-aarch64'])

if __name__=='__main__':unittest.main()
