from pathlib import Path
import sqlite3
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from cuda_trace import durations
from kernel_budget import parse


class Trace(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
        CREATE TABLE StringIds(id, value);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(shortName,start,end,streamId);
        INSERT INTO StringIds VALUES (1,'n2_test'), (2,'n2_xyz');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (1, 2000, 12000, 13), (2, 15000, 30000, 13), (1, 30000, 35000, 13);
        """)
        self.output = "[prefill] end=1024 n=1024 wall_us=0.04 measured_us=0.00\n"

    def test_roundtrip(self):
        profile = parse(durations(self.db, self.output))
        self.assertEqual(profile["n"], 1024)
        self.assertEqual(profile["kernels"]["n2_test"], (2, .01465))
        self.assertEqual(profile["kernels"]["n2_xyz"], (1, .01465))

    def test_wrong_window(self):
        for out in ("", self.output*2, self.output.replace("0.04", "0.01")):
            with self.assertRaises(ValueError):
                list(durations(self.db, out))
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=11 WHERE shortName=1")
        with self.assertRaises(ValueError):
            list(durations(self.db, self.output))

    def test_wrong_name(self):
        self.db.execute("UPDATE StringIds SET value='arbitrary'")
        with self.assertRaises(ValueError):
            list(durations(self.db, self.output))


if __name__ == "__main__":
    unittest.main()
