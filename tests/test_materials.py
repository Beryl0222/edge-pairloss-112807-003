"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(sum(row[0]=="d5" for row in events["observations"]) == 2)
        self.assertTrue(any(row[1] == events["delta_alias"][1] for row in events["observations"]))
        self.assertTrue(not tensors["isolated"][0].any())
        self.assertTrue(float(tensors["temperature"][1]) < 0.001)
