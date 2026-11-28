import unittest

from oblivion.voice import available_speech_voices, voice_speed


class VoiceConfigurationTests(unittest.TestCase):
    def test_voice_choices_are_feminine_and_english(self):
        voices = available_speech_voices()
        self.assertIn(("af_heart", "Heart · American English"), voices)
        self.assertIn(("bf_emma", "Emma · British English"), voices)
        self.assertTrue(voices)
        self.assertTrue(all(name.endswith(("American English", "British English")) for _, name in voices))

    def test_voice_delivery_presets_change_speed(self):
        self.assertLess(voice_speed("sultry"), voice_speed("measured"))
        self.assertGreater(voice_speed("crisp"), voice_speed("measured"))


if __name__ == "__main__":
    unittest.main()
