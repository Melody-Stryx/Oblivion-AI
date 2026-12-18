import hashlib
import struct

from oblivion.assets import void_eye_png_bytes


def test_void_eye_asset_is_faded_png():
    data = void_eye_png_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (300, 300)
    assert hashlib.sha256(data).hexdigest() == "23357dbcdba0b5eae960415609f0cbb769d887c933e112c74850601d5a099037"
