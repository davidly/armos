"""Compiler reference selection follows guest ELF metadata, never host OS/tools."""
import contextlib
import gzip
import io
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('compiler_reference_runner', Path(__file__).resolve().parents[1] / 'runall.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


def elf(comments, wide=True, endian='<'):
    names = b'\0.shstrtab\0.comment\0'
    content = b'\0'.join(x.encode() for x in comments) + b'\0'
    layout = endian + ('IIQQQQIIQQ' if wide else 'IIIIIIIIII')
    size = struct.calcsize(layout)
    offset = 64
    start = offset + 3 * size
    data = bytearray(start + len(names) + len(content))
    data[:7] = b'\x7fELF' + bytes([2 if wide else 1, 1 if endian == '<' else 2, 1])
    struct.pack_into(endian + ('Q' if wide else 'I'), data, 40 if wide else 32, offset)
    struct.pack_into(endian + 'HHH', data, 58 if wide else 46, size, 3, 1)
    struct.pack_into(layout, data, offset + size, 1, 3, 0, 0, start, len(names), 0, 0, 1, 0)
    struct.pack_into(layout, data, offset + 2 * size, 11, 1, 0, 0, start + len(names), len(content), 0, 0, 1, 0)
    data[start:start + len(names)] = names
    data[start + len(names):] = content
    return bytes(data)


class CompilerReferences(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def binary(self, name, comments, **kwargs):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(elf(comments, **kwargs))
        return path

    def fixture(self):
        self.binary('guests/a', ['GCC: (Buildroot) 14.3.0', 'Homebrew clang version 17.0.3'])
        self.binary('guests/b', ['GCC: (GNU) 14.3.0', 'Ubuntu clang version 21.1.8 (6ubuntu1)'])
        cases = [m.Case(name, 'c', opt=opt, steps=[m.Step('guests/' + name, label='guests/' + name)])
                 for name, opt in [('a', '2'), ('b', 'fast')]]
        entries = {}
        for name, opt, following in [('a', '2', 'guests/b'), ('b', 'fast', 'guests/end')]:
            entries['guests/' + name] = {'optimization': opt, 'next_label': following, 'compilers': {
                'Homebrew clang version 17.0.3': {'output': None},
                'Ubuntu clang version 21.1.8 (6ubuntu1)': {'output': 'new result\n'}}}
        manifest = {'version': 1, 'cases': entries}
        output = {'compiler_references': 'variants.gz'}
        self.save(manifest)
        return output, cases, manifest, 'guests/a\nold result\nguests/b\nold result\nguests/end\nshared result\n'

    def save(self, manifest):
        (self.root / 'variants.gz').write_bytes(gzip.compress(json.dumps(manifest).encode()))

    def test_elf32_64_and_both_byte_orders_prefer_clang_over_startup_gcc(self):
        for wide in [False, True]:
            for endian in ['<', '>']:
                p = self.binary('guest', ['GCC: (GNU) 14.3.0', 'Ubuntu clang version 21.1.8 (6ubuntu1)'], wide=wide, endian=endian)
                self.assertEqual(m.elf_compiler(p), 'Ubuntu clang version 21.1.8 (6ubuntu1)')

    def test_gcc_version_ignores_duplicate_startup_producers(self):
        p = self.binary('guest', ['GCC: (Buildroot custom) 14.3.0', 'GCC: (GNU) 14.3.0'])
        self.assertEqual(m.elf_compiler(p), 'GCC 14.3.0')

    def test_arm_gnu_version_with_build_date(self):
        p = self.binary('guest', ['GCC: (Arm GNU Toolchain 14.3.Rel1 (Build arm-14.174)) 14.3.1 20250623'])
        self.assertEqual(m.elf_compiler(p), 'GCC 14.3.1')

    def test_missing_ambiguous_and_malformed_metadata_fail(self):
        for comments in [[], ['unrelated string'], ['clang version 17.0.3', 'clang version 21.1.8'],
                         ['GCC: (GNU) 13.2.0', 'GCC: (GNU) 14.3.0']]:
            with self.assertRaises(ValueError): m.elf_compiler(self.binary('guest', comments))
        p = self.root / 'bad'
        for data in [b'not ELF', elf(['clang version 17.0.3'])[:90]]:
            p.write_bytes(data)
            with self.assertRaises(ValueError): m.elf_compiler(p)

    def test_mixed_compilers_select_per_binary_on_every_host(self):
        output, cases, manifest, reference = self.fixture()
        for host in ['darwin', 'linux', 'win32']:
            with mock.patch.object(m.sys, 'platform', host):
                actual, identities = m.compiler_reference(self.root, output, reference, cases)
            self.assertEqual(actual, reference.replace('guests/b\nold result', 'guests/b\nnew result'))
            self.assertEqual(len(identities), 2)
            self.assertTrue(all(len(i['sha256']) == 64 for i in identities))
            # Real numeric changes must remain visible after selecting a reference.
            self.assertNotEqual(actual, actual.replace('new result', 'wrong result'))

    def test_windows_clang_uses_same_release_reference(self):
        output, cases, _, reference = self.fixture()
        self.binary('guests/b', ['clang version 21.1.8'])
        actual, identities = m.compiler_reference(self.root, output, reference, cases)
        self.assertEqual(actual, reference.replace('guests/b\nold result', 'guests/b\nnew result'))
        self.assertEqual(identities[1]['compiler'], 'clang version 21.1.8')
        self.assertEqual(identities[1]['reference_compiler'], 'Ubuntu clang version 21.1.8 (6ubuntu1)')

    def test_nearest_version_stays_within_the_same_family_and_major(self):
        versions = ['GCC 14.3.0', 'GCC 14.0.0', 'GCC 15.2.0', 'clang version 14.2.3']
        self.assertEqual(m.closest_compiler('GCC 14.2.3', versions), 'GCC 14.3.0')
        self.assertIsNone(m.closest_compiler('GCC 16.0.0', versions))
        tied = ['Homebrew clang version 21.1.8', 'Ubuntu clang version 21.1.8']
        self.assertIsNone(m.closest_compiler('clang version 21.1.8', tied))
        self.assertEqual(m.closest_compiler('Ubuntu clang version 21.1.9', tied), tied[1])

    def test_unknown_compiler_does_not_fall_back_to_common_reference(self):
        output, cases, manifest, reference = self.fixture()
        self.binary('guests/a', ['Homebrew clang version 99.0.0'])
        with self.assertRaisesRegex(ValueError, 'No validated compiler reference.*99.0.0'):
            m.compiler_reference(self.root, output, reference, cases)

    def test_optimization_and_reference_boundaries_are_checked(self):
        output, cases, manifest, reference = self.fixture()
        cases[0].opt = '3'
        with self.assertRaisesRegex(ValueError, 'optimization mismatch'):
            m.compiler_reference(self.root, output, reference, cases)
        cases[0].opt = '2'
        for text in [reference.replace('guests/end', 'missing'), reference + 'guests/a\nextra\n']:
            with self.assertRaises(ValueError): m.compiler_reference(self.root, output, text, cases)

    def test_identical_output_uses_shared_reference(self):
        output, cases, manifest, reference = self.fixture()
        manifest['cases']['guests/b']['compilers']['Ubuntu clang version 21.1.8 (6ubuntu1)']['output'] = None
        self.save(manifest)
        actual, _ = m.compiler_reference(self.root, output, reference, cases)
        self.assertEqual(actual, reference)

    def test_compiler_selected_numeric_results_are_strict(self):
        a = 'cast: types int32 + int16, size 2, sumA 1, sumB 2, sumC 3'
        b = a.replace('sumB 2', 'sumB 4')
        self.assertEqual(m.comparison_actual([a], [b]), ([a], 1))
        self.assertEqual(m.comparison_actual([a], [b], allow_type_variants=False), ([b], 0))
        self.assertEqual(m.comparison_actual(['r32 acos: 1.24685'], ['r32 acos: 1.2468501'],
                                            allow_type_variants=False), (['r32 acos: 1.24685'], 1))

    def test_unknown_compiler_fails_command_and_report_even_when_execution_passes(self):
        output, cases, manifest, reference = self.fixture()
        for entry in manifest['cases'].values(): entry['optimization'] = ''
        self.save(manifest)
        self.binary('guests/a', ['clang version 99.0.0'])
        output.update(path='actual.txt', baseline='baseline.txt', suites=['c'])
        (self.root / 'baseline.txt').write_text(reference)
        profile = {'name': 'armos', 'outputs': [output], 'suites': [{'id': 'c', 'segments': [
            {'kind': 'once', 'name': name, 'binary': 'guests/' + name, 'label': 'guests/' + name}
            for name in ['a', 'b']]}]}
        (self.root / 'test_suites.json').write_text(json.dumps({'default': 'armos', 'profiles': {'armos': profile}}))
        results = [{'name': name, 'status': 'passed', 'stdout': 'guests/' + name + '\nold result\n',
                    'stderr': ''} for name in ['a', 'b']]
        with mock.patch.object(m, 'execute', return_value=results), contextlib.redirect_stdout(io.StringIO()):
            code = m.main(['--emulator', sys.executable], root=self.root)
        self.assertEqual(code, 1)
        report = json.loads((self.root / 'runall_results.json').read_text())
        self.assertEqual(report['counts']['passed'], 2)
        self.assertFalse(report['comparisons'][0]['matched'])
        self.assertIn('No validated compiler reference', report['comparisons'][0]['reason'])

    def test_unconfigured_outputs_retain_existing_behavior(self):
        self.assertEqual(m.compiler_reference(self.root, {}, 'shared', []), ('shared', []))


if __name__ == '__main__': unittest.main()
