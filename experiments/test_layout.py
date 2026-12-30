"""Public archive links, new-version isolation and inclusion boundaries."""
import re
import unittest
from pathlib import Path
from tools.publication import ALLOWED, PRIVATE

TOP = Path(__file__).resolve().parents[1]
EX = TOP/"experiments/v1.0"
REPORT = TOP/"reports/v1.0"


class Layout(unittest.TestCase):
    def test_index_and_links(self):
        for p in (TOP/"README.md", TOP/"experiments/README.md", TOP/"reports/README.md",
                  EX/"README.md", REPORT/"V10.md", REPORT/"V10_tables.md"):
            s = p.read_text(encoding="utf8")
            self.assertIn("V1.0", s)
            for name in re.findall(r"\]\(([^)]+)\)", s):
                if name.startswith(("https://", "#")):
                    continue
                dest = (p.parent/name.split("#")[0]).resolve()
                self.assertTrue(dest.is_relative_to(TOP) and dest.exists(), (p, name))

    def test_unique_sources(self):
        paths = [*EX.glob("src/*.py"), *EX.glob("tests/*.py"), EX/"run10.sh", EX/"configs/v10.json"]
        self.assertEqual(len({p.name.casefold() for p in paths}), len(paths))
        for p in paths:
            self.assertTrue(ALLOWED.fullmatch(p.relative_to(TOP).as_posix()), p)
            self.assertFalse(PRIVATE.search(p.read_text(encoding="utf8")), p)

    def test_no_private_paths(self):
        for name in ("experiments/v1.0/weights/a.pt", "experiments/v1.0/data/input.jsonl",
                     "experiments/v1.0/logs/run.log", "reports/v1.0/V10.html",
                     "experiments/v1.0/src/nested/x10.py", "experiments/v1.0/configs/private.json"):
            self.assertFalse(ALLOWED.fullmatch(name))

    def test_sections(self):
        s = (REPORT/"V10.md").read_text(encoding="utf8")
        self.assertIn("## 摘要", s)
        self.assertEqual(len(re.findall("^## [一二三四五六七八]、", s, re.M)), 8)
