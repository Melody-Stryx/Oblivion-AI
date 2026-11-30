import io
import unittest
from unittest.mock import patch

from PIL import Image

from oblivion.capture import ScreenCapture


class FakeShot:
    size = (320, 180)
    rgb = bytes([20, 40, 60]) * (320 * 180)


class FakeSession:
    monitors = [None, {"left": 0, "top": 0, "width": 320, "height": 180}]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def grab(self, monitor):
        return FakeShot()


class ScreenSequenceTests(unittest.TestCase):
    def test_sequence_capture_returns_contact_sheet_without_saving_frames(self):
        with patch("oblivion.capture.mss.mss", return_value=FakeSession()):
            payload = ScreenCapture(max_width=320).sequence_jpeg(duration=0.5, fps=2)
        image = Image.open(io.BytesIO(payload))
        self.assertEqual(image.format, "JPEG")
        self.assertGreaterEqual(image.width, 320)
        self.assertGreater(image.height, 180)


if __name__ == "__main__":
    unittest.main()
