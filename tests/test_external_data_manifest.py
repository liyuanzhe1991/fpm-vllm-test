from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "external_data_manifest", ROOT / "scripts/external_data_manifest.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ExternalDataManifestTest(unittest.TestCase):
    def test_build_and_verify_detects_content_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "nested").mkdir()
            (source / "a.txt").write_text("alpha\n")
            (source / "nested/b.bin").write_bytes(b"beta")

            manifest = MODULE.build(source)
            self.assertEqual(manifest["file_count"], 2)
            self.assertEqual(
                MODULE.verify(source, manifest, strict=True)["status"], "pass"
            )

            (source / "a.txt").write_text("changed\n")
            result = MODULE.verify(source, manifest, strict=True)
            self.assertEqual(result["status"], "fail")
            self.assertEqual(result["mismatched"][0]["path"], "a.txt")


if __name__ == "__main__":
    unittest.main()
