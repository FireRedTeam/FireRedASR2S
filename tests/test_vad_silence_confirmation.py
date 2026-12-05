import importlib
from pathlib import Path
import sys
import types
import unittest


def load_postprocessor():
    # Load the standalone NumPy postprocessor without model-dependent package initializers.
    package_name = "_vad_postprocessor_fixture"
    package = types.ModuleType(package_name)
    root = Path(__file__).resolve().parents[1]
    package.__path__ = [str(root / "fireredasr2s" / "fireredvad" / "core")]
    sys.modules[package_name] = package
    try:
        return importlib.import_module(f"{package_name}.vad_postprocessor").VadPostprocessor
    finally:
        for suffix in ("", ".constants", ".vad_postprocessor"):
            sys.modules.pop(package_name + suffix, None)


VadPostprocessor = load_postprocessor()


def make_postprocessor(**overrides):
    options = {
        "smooth_window_size": 1,
        "prob_threshold": 0.5,
        "min_speech_frame": 2,
        "max_speech_frame": 100,
        "min_silence_frame": 3,
        "merge_silence_frame": 0,
        "extend_speech_frame": 0,
    }
    return VadPostprocessor(**(options | overrides))


class VadSilenceConfirmationTest(unittest.TestCase):
    def test_full_pipeline_stops_at_first_frame_of_confirmed_pause(self):
        vad = make_postprocessor()
        decisions = vad.process([0.95] * 6 + [0.05] * 4)
        self.assertEqual(decisions, [1] * 6 + [0] * 4)
        self.assertEqual(vad.decision_to_segment(decisions)[0], (0, 0.06))

    def test_short_pause_followed_by_speech_is_preserved(self):
        vad = make_postprocessor()
        decisions = vad._smooth_preds_with_state_machine([1] * 6 + [0] * 2 + [1] * 4)
        self.assertEqual(decisions, [1] * 12)

    def test_unconfirmed_tail_at_end_is_preserved(self):
        vad = make_postprocessor()
        self.assertEqual(vad._smooth_preds_with_state_machine([1] * 6 + [0] * 2), [1] * 8)

    def test_explicit_extension_still_pads_speech(self):
        vad = make_postprocessor(extend_speech_frame=1)
        decisions = vad.process([0.95] * 6 + [0.05] * 5)
        self.assertEqual(decisions, [1] * 7 + [0] * 4)

    def test_explicit_merge_still_connects_a_confirmed_short_gap(self):
        vad = make_postprocessor(merge_silence_frame=5)
        decisions = vad.process([0.95] * 6 + [0.05] * 4 + [0.95] * 6)
        self.assertEqual(decisions, [1] * 16)
