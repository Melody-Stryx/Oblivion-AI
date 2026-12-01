import sys
import types
import unittest
from unittest.mock import Mock, patch

import oblivion.voice as voice
from oblivion.speaker import SpeakerVerifier, SpeakerVerificationError

from oblivion.voice import DEFAULT_VOICE, DEFAULT_VOICE_STYLE, available_speech_voices, voice_speed, _speech_chunks, _limit_speech_length


class SpeakerVerificationTests(unittest.TestCase):
    def test_profile_uses_multiple_samples_and_verifies_matching_voice(self):
        first = [1.0] + [0.0] * 191
        second = [0.98, 0.02] + [0.0] * 190
        third = [0.99, 0.0, 0.01] + [0.0] * 189
        profile = SpeakerVerifier.build_profile([first, second, third])
        accepted, score = SpeakerVerifier.verify_embedding(first, profile)
        self.assertTrue(accepted)
        self.assertGreater(score, 0.99)
        self.assertTrue(SpeakerVerifier.validate_profile(profile))
        other = [0.0, 1.0] + [0.0] * 190
        rejected, other_score = SpeakerVerifier.verify_embedding(other, profile)
        self.assertFalse(rejected)
        self.assertLess(other_score, profile["threshold"])

    def test_profile_requires_three_samples_and_validates_dimensions(self):
        with self.assertRaises(SpeakerVerificationError):
            SpeakerVerifier.build_profile([[1.0, 0.0]])
        with self.assertRaises(SpeakerVerificationError):
            SpeakerVerifier.build_profile([[1.0, 0.0], [1.0, 0.0], [1.0]])
        with self.assertRaises(SpeakerVerificationError):
            SpeakerVerifier.build_profile([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


class VoiceConfigurationTests(unittest.TestCase):
    def test_voice_choices_are_feminine_and_english(self):
        voices = available_speech_voices()
        self.assertIn(("af_heart", "Heart · American English"), voices)
        self.assertIn(("af_aoede", "Aoede · American English"), voices)
        self.assertEqual(DEFAULT_VOICE, "af_aoede")
        self.assertEqual(DEFAULT_VOICE_STYLE, "sultry")
        self.assertIn(("bf_emma", "Emma · British English"), voices)
        self.assertTrue(voices)
        self.assertTrue(all(name.endswith(("American English", "British English")) for _, name in voices))

    def test_long_spoken_reply_is_bounded_and_prefers_sentence_boundary(self):
        text = " ".join(["extra"] * 85) + " sentence ends here. " + " ".join(["tail"] * 30)
        spoken = _limit_speech_length(text, max_words=100)
        self.assertLessEqual(len(spoken.split()), 100)
        self.assertTrue(spoken.endswith("."))

    def test_short_spoken_reply_is_preserved(self):
        text = "That's the module capacity. You have room for one more upgrade."
        self.assertEqual(_limit_speech_length(text), text)

    def test_speech_is_split_into_early_playback_chunks(self):
        chunks = _speech_chunks("First sentence. Second sentence. " + ("A long sentence " * 30))
        self.assertEqual(chunks[0], "First sentence. Second sentence.")
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 220 for chunk in chunks))

    def test_voice_delivery_presets_change_speed(self):
        self.assertLess(voice_speed("sultry"), voice_speed("measured"))
        self.assertGreater(voice_speed("crisp"), voice_speed("measured"))

    def test_voice_listener_starts_listening_immediately(self):
        listener = voice.VoiceListener(speaker_profile={"version": 1})
        self.assertFalse(listener._paused.is_set())
        listener.pause()
        self.assertTrue(listener._paused.is_set())
        listener.resume()
        self.assertFalse(listener._paused.is_set())

    def test_speech_output_can_be_stopped(self):
        sounddevice = types.ModuleType("sounddevice")
        sounddevice.stop = Mock()
        thread = voice.SpeechOutputThread("A short test.")
        with patch.dict(sys.modules, {"sounddevice": sounddevice}):
            thread.stop()
        self.assertTrue(thread._stop.is_set())
        sounddevice.stop.assert_called_once_with()


    def test_engine_uses_supported_kokoro_factory_and_basic_optimisation(self):
        session = object()
        engine = object()
        options = types.SimpleNamespace()
        ort = types.SimpleNamespace(
            SessionOptions=Mock(return_value=options),
            ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL="sequential"),
            GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_BASIC="basic"),
            InferenceSession=Mock(return_value=session),
        )
        kokoro = types.ModuleType("kokoro_onnx")
        kokoro.Kokoro = types.SimpleNamespace(from_session=Mock(return_value=engine))
        status = types.SimpleNamespace(emit=Mock())

        with patch.dict(sys.modules, {
            "onnxruntime": ort,
            "kokoro_onnx": kokoro,
        }), patch.object(voice, "ensure_voice_assets", return_value=("model.onnx", "voices.bin")), patch.object(voice, "_ENGINE", None):
            result = voice.get_voice_engine(status)

        self.assertIs(result, engine)
        self.assertEqual(options.intra_op_num_threads, 2)
        self.assertEqual(options.inter_op_num_threads, 1)
        self.assertEqual(options.execution_mode, "sequential")
        self.assertEqual(options.graph_optimization_level, "basic")
        kokoro.Kokoro.from_session.assert_called_once_with(session, "voices.bin")
        self.assertIn("Neural voice ready.", [call.args[0] for call in status.emit.call_args_list])


if __name__ == "__main__":
    unittest.main()
