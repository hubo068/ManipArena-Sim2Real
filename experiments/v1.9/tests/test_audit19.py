"""Exercise the real training-audit entry before launching any paid unit."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))


class Audit19(unittest.TestCase):
    def test_population_is_called_with_registered_root(self):
        import train19
        with patch.object(train19,"setup"), patch.object(train19,"upstream",return_value=("meta",None)), \
                patch("science10.population",side_effect=StopIteration) as call:
            with self.assertRaises(StopIteration):
                train19.audit(None)
            call.assert_called_once_with(Path(__file__).resolve().parents[3],"meta")
