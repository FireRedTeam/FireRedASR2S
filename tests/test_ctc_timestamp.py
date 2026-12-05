import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


def load_asr_class():
    path = Path(__file__).resolve().parents[1] / "fireredasr2s" / "fireredasr2" / "asr.py"
    name = "timestamp_fixture.asr"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    dependencies = {
        "data.asr_feat": "ASRFeatExtractor",
        "models.fireredasr_aed": "FireRedAsrAed",
        "models.fireredasr_llm": "FireRedAsrLlm",
        "models.lstm_lm": "LstmLm",
        "models.param": "count_model_parameters",
        "tokenizer.aed_tokenizer": "ChineseCharEnglishSpmTokenizer",
        "tokenizer.llm_tokenizer": "LlmTokenizerWrapper",
    }
    stubs = {name: module, "torch": types.ModuleType("torch")}
    stubs["torch"].no_grad = lambda: lambda func: func
    for suffix, symbol in dependencies.items():
        qualified_name = f"timestamp_fixture.{suffix}"
        dependency = types.ModuleType(qualified_name)
        setattr(dependency, symbol, object)
        stubs[qualified_name] = dependency
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module.FireRedAsr2


class FakeTokenizer:
    def detokenize(self, token_ids, *_):
        return str(token_ids[0])

    def merge_spm_timestamp(self, timestamp):
        return timestamp


class TimestampTest(unittest.TestCase):
    def timestamps(self, hypothesis, duration=8):
        cls = load_asr_class()
        recognizer = cls.__new__(cls)
        recognizer.tokenizer = FakeTokenizer()
        return recognizer._get_and_fix_timestamp(hypothesis, [1, 2], duration)

    def test_reference_alignment_keeps_silence(self):
        self.assertEqual(
            self.timestamps({"timestamp": ([1.0, 4.0], [2.0, 5.0])}),
            [["1", 0.94, 1.94], ["2", 3.94, 4.94]],
        )

    def test_overlapping_alignment_is_clipped_and_bounded(self):
        self.assertEqual(
            self.timestamps({"timestamp": ([0.0, 1.5], [2.0, 10.0])}),
            [["1", 0, 1.94], ["2", 1.94, 8]],
        )

    def test_reversed_end_does_not_precede_start(self):
        self.assertEqual(
            self.timestamps({"timestamp": ([1.0, 4.0], [2.0, 3.0])}),
            [["1", 0.94, 1.94], ["2", 3.94, 3.94]],
        )

    def test_missing_alignment_keeps_evenly_spaced_fallback(self):
        self.assertEqual(
            self.timestamps({}),
            [["1", 0, 4], ["2", 4, 8]],
        )
