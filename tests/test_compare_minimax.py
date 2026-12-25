import unittest
from threading import Barrier
from unittest.mock import patch

from tools.compare_minimax import measure, paired_specs, prepare, sample, main


class CompareTests(unittest.TestCase):
    def test_matched(self):
        a, b = paired_specs()
        self.assertNotEqual(a["service"], b["service"])
        for spec in (a, b):
            self.assertEqual((spec["max_containers"], spec["max_inputs"]), (1, 2))
        self.assertEqual(prepare(a, sample(1, "serial"))[0], prepare(b, sample(1, "paired"))[0])
        self.assertNotEqual(sample(1, "serial")["id"], sample(1, "paired")["id"])

    def test_parallel_clients(self):
        barrier = Barrier(2, timeout=4)

        def call(item):
            barrier.wait()
            return {"status": "completed"}

        row = measure(call, "paired", 2)
        self.assertEqual(len(row["seconds"]), 4)
        self.assertAlmostEqual(row["images_per_minute"] * row["wall_s"], 240)

    def test_incomplete_is_not_throughput(self):
        with self.assertRaises(RuntimeError):
            measure(lambda _: {"status": "uncertain"}, "paired", 2)

    def test_offline(self):
        with patch("sys.argv", ["compare"]), patch("tools.compare_minimax.run") as run:
            main()
            run.assert_not_called()
