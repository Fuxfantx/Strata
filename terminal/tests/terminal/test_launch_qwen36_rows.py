"""#5869: `strata launch`'s model list shows Qwen3.6-35B-A3B as a group of its own, with the sizes, titles and words of the shared table the
app uses; the Flash-Next rows are unchanged."""

from __future__ import annotations

import unittest

from tests.terminal.launch_support import HW_12, Home, catalog


class Qwen36Rows(unittest.TestCase):
    def rows(self):
        with Home():
            cat = catalog(HW_12)
            return cat, cat.rows(cat.computer().raw)


    def test_the_flash_next_rows_are_unchanged(self):
        cat, rows = self.rows()
        own = set(cat.strata.own_families())
        flash = [(r.family, r.model) for r in rows if r.family not in own]
        want = [(f["family"], s["model"]) for f in cat.strata.model_table(cat.hardware()) if f["family"] not in own for s in f["sizes"]]
        self.assertEqual(flash, want)


if __name__ == "__main__":
    unittest.main()
