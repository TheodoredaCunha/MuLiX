import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf
import torch

from classify import MuLiX


class TrackPoolingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "track.wav"
        self.model = MuLiX.__new__(MuLiX)
        self.model._encode_segment = Mock(side_effect=[
            torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]]), torch.tensor([[1., 0.]])
        ])

    def encode(self, seconds):
        sf.write(self.path, np.zeros((seconds * 8000, 2)), 8000)
        return self.model._encode_track(self.path)

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "Empty audio"):
            self.encode(0)

    def test_short(self):
        torch.testing.assert_close(self.encode(5), torch.tensor([[1., 0.]]))

    def test_full_segments(self):
        expected = torch.nn.functional.normalize(torch.tensor([[1., 1.]]))
        torch.testing.assert_close(self.encode(20), expected)
        self.assertEqual(self.model._encode_segment.call_count, 2)

    def test_partial_tail(self):
        expected = torch.nn.functional.normalize(torch.tensor([[1.5, 1.]]))
        torch.testing.assert_close(self.encode(25), expected)
        calls = self.model._encode_segment.call_args_list
        self.assertEqual([len(c.args[0]) for c in calls], [80000, 80000, 40000])
