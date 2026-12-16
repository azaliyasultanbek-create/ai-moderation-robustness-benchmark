"""Tests for the revision code: held-out operators, normalizer variants, Task-3 import."""
import unittest
from src.normalize import LEET, LOOKALIKE, make_normalizer, normalize
from src.perturbations import HELDOUT_TYPES, HOMOGLYPH_MAP_HELDOUT, LEET_MAP_HELDOUT, SEPARATORS_HELDOUT, perturb_text
TEXT = 'you are a stupid idiot and total trash, @user #tag http://x.co'

class TestHeldOut(unittest.TestCase):

    def test_heldout_chars_not_known_to_normalizer(self):
        """Held-out operators must use only characters that N does not map (Rev.2 M2b)."""
        n_chars = set(LOOKALIKE) | set(LEET) | set('.*_-')
        used = set(''.join(LEET_MAP_HELDOUT.values())) | set(HOMOGLYPH_MAP_HELDOUT.values()) | set(SEPARATORS_HELDOUT)
        self.assertFalse(used & n_chars, used & n_chars)

    def test_heldout_deterministic_and_changes_text(self):
        for k in HELDOUT_TYPES:
            a = perturb_text(TEXT, k, 0.5, 4, 42, 'id1').text
            b = perturb_text(TEXT, k, 0.5, 4, 42, 'id1').text
            self.assertEqual(a, b)
            self.assertNotEqual(a, TEXT)
            self.assertIn('@user', a)

    def test_normalizer_does_not_invert_heldout(self):
        for k in HELDOUT_TYPES:
            pert = perturb_text(TEXT, k, 1.0, 4, 42, 'id1').text
            self.assertNotEqual(normalize(pert), normalize(TEXT))

class TestNormalizerVariants(unittest.TestCase):

    def test_default_unchanged(self):
        self.assertEqual(make_normalizer('N')('1d10t'), 'idiot')
        self.assertEqual(normalize('st*up.id traaaash'), 'stupid trash')

    def test_leave_one_out(self):
        self.assertEqual(make_normalizer('N-r4')('1d10t'), '1d10t')
        self.assertEqual(make_normalizer('N-r5')('traaaash'), 'traaaash')
        self.assertEqual(make_normalizer('N-r3')('st*upid'), 'st*upid')
        self.assertEqual(make_normalizer('N-r2')('іdiot'), 'іdiot')
        self.assertEqual(make_normalizer('N-r1')('IDIOT'), 'IDIOT')

    def test_case_preserving(self):
        self.assertEqual(make_normalizer('N-case')('IdIoT ІDІOT'), 'IdIoT IDIOT')

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            make_normalizer('N-r9')
if __name__ == '__main__':
    unittest.main()
