"""Calling the attribution kernel inside the training audit must not reset torch."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))


class SetupTest(unittest.TestCase):
    def test_audit_owns_thread_configuration(self):
        import attribution18
        with patch("train05.setup", side_effect=AssertionError("duplicate setup")), \
                patch("base10.upstream", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                attribution18.compute(None)
