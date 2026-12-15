"""Check scalar bit operations, mask encodings, bitfield ranges, and small copies."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class IntegerDecodeTests(unittest.TestCase):
    def test_masks_bitfields_and_small_copies(self):
        compiler = shlex.split(os.environ.get('CXX', '')) or [shutil.which('clang++') or shutil.which('g++') or '']
        if not compiler or not shutil.which(compiler[0]):
            self.skipTest('A native C++ compiler is required')
        with tempfile.TemporaryDirectory(prefix='armos-integer-') as directory:
            binary = Path(directory)/'integer_decode'
            for flags in (['-O2', '-DNDEBUG'], ['-O0', '-g']):
                result = subprocess.run(compiler + flags + ['-std=c++14', '-fsigned-char', '-I', str(ROOT),
                    str(ROOT/'tests/integer_decode.cxx'), '-o', str(binary)], capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('17160 scalar bit/count/reverse cases passed', result.stdout)
                self.assertIn('15 reserved compiler instruction encodings rejected', result.stdout)
                self.assertIn('11328 logical masks and 122880 unsigned bitfield cases passed', result.stdout)


if __name__ == '__main__':
    unittest.main()
