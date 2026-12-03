"""The models that carry a picture reader describe it in setup's catalogue: `setup.MODELS` and the family entry say "vision": True.

The reader itself is the engine component's `strata-vision` (port/engine/strata-vision.cpp, llama.cpp's mtmd on an mmproj file),
so this checks the catalogue only: the Gyro sizes must read pictures, and they must be the sizes setup installs.
"""

import unittest


class VisionGgufMetaTest(unittest.TestCase):
    def test_the_gyro_sizes_read_pictures(self):
        import setup
        for model in ("Gyro-S", "Gyro-M"):
            self.assertIs(setup.MODELS[model].get("vision"), True)
        self.assertIs(setup.FAMILIES["gyro"].get("vision"), True)


if __name__ == "__main__":
    unittest.main()
