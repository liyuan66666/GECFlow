import hashlib
import unittest
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data" / "Human-test"


class HumanTestIntegrityTests(unittest.TestCase):
    def test_rows_and_m2_source_alignment(self):
        sources = (DATA / "human_test.src").read_text(encoding="utf-8").splitlines()
        targets = (DATA / "human_test.tgt").read_text(encoding="utf-8").splitlines()
        blocks = (
            (DATA / "human_test.tgt.para.m2")
            .read_text(encoding="utf-8")
            .strip()
            .split("\n\n")
        )

        self.assertEqual(len(sources), 2683)
        self.assertEqual(len(targets), 2683)
        self.assertEqual(len(blocks), 2683)

        for index, (source, block) in enumerate(zip(sources, blocks), start=1):
            m2_source = next(line[2:] for line in block.splitlines() if line.startswith("S "))
            self.assertEqual(
                "".join(m2_source.split()),
                "".join(source.split()),
                f"M2 source mismatch at row {index}",
            )

    def test_sha256_manifest_matches_files(self):
        expected = {}
        for line in (DATA / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, filename = line.split(maxsplit=1)
            expected[filename.strip()] = digest

        for filename, digest in expected.items():
            actual = hashlib.sha256((DATA.parents[1] / filename).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"checksum mismatch for {filename}")
        self.assertEqual(len(expected), 3)


if __name__ == "__main__":
    unittest.main()
