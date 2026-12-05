import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


def load_features():
    path = Path(__file__).resolve().parents[1] / "fireredasr2s" / "fireredasr2" / "data" / "asr_feat.py"
    spec = importlib.util.spec_from_file_location("asr_feat_test_module", path)
    module = importlib.util.module_from_spec(spec)
    original_torch = sys.modules.get("torch")
    sys.modules["torch"] = types.ModuleType("torch")
    try:
        spec.loader.exec_module(module)
    finally:
        if original_torch is None:
            del sys.modules["torch"]
        else:
            sys.modules["torch"] = original_torch
    return module


def write_wav(path, samples, encoding):
    rate = 16000
    waveform = samples.tobytes()
    sample_size = samples.dtype.itemsize
    fmt = struct.pack("<HHIIHH", encoding, 1, rate, rate * sample_size, sample_size, sample_size * 8)
    data = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    data += b"data" + struct.pack("<I", len(waveform)) + waveform
    path.write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data)


class FloatWavTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features = load_features()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.pcm_path = Path(directory.name) / "pcm.wav"
        self.float_path = Path(directory.name) / "float.wav"
        self.waveform = np.rint(8192 * np.sin(np.arange(3200) * np.pi / 32)).astype("<i2")
        write_wav(self.pcm_path, self.waveform, 1)
        write_wav(self.float_path, (self.waveform / 32768.0).astype("<f4"), 3)

    def test_native_filterbank_matches_equivalent_integer_pcm(self):
        fbank = self.features.KaldifeatFbank(dither=0.0)
        pcm = fbank(str(self.pcm_path))
        floating = fbank(str(self.float_path))
        self.assertEqual(pcm.shape, (18, 80))
        np.testing.assert_allclose(floating, pcm, atol=1e-6, rtol=0)

    def test_extractor_file_path_matches_native_pcm_before_torch(self):
        recognizer = self.features.ASRFeatExtractor("")
        observed = []

        def capture(wav):
            observed.append(wav)
            return np.zeros((0, 80))

        recognizer.fbank = capture
        recognizer([str(self.float_path), str(self.pcm_path)], ["float", "pcm"])
        self.assertEqual([rate for rate, _ in observed], [16000, 16000])
        for _, samples in observed:
            np.testing.assert_array_equal(samples, self.waveform)

    def test_loader_that_returns_a_normalized_float_array(self):
        normalized = (self.waveform / 32768.0).astype(np.float32)
        fbank = self.features.KaldifeatFbank(dither=0.0)
        pcm = fbank(str(self.pcm_path))
        with patch.object(self.features.kaldiio, "load_mat", return_value=(16000, normalized)):
            floating = fbank(str(self.float_path))
        np.testing.assert_allclose(floating, pcm, atol=1e-6, rtol=0)

    def test_unsupported_integer_wav_retains_the_loader_error(self):
        path = self.pcm_path.with_name("pcm32.wav")
        write_wav(path, self.waveform.astype("<i4"), 1)
        fbank = self.features.KaldifeatFbank(dither=0.0)
        with self.assertRaisesRegex(ValueError, "bytes_per_sample"):
            fbank(str(path))

    def test_in_memory_pcm_scale_float_is_not_scaled_again(self):
        fbank = self.features.KaldifeatFbank(dither=0.0)
        np.testing.assert_allclose(
            fbank((16000, self.waveform.astype(np.float32))),
            fbank(str(self.pcm_path)),
            atol=1e-6,
            rtol=0,
        )
