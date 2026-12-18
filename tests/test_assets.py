import hashlib
import struct

from oblivion.assets import void_eye_png_bytes


def test_void_eye_asset_is_faded_png():
    data = void_eye_png_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (300, 300)
    assert hashlib.sha256(data).hexdigest() == "500f4aa427535c61042548a0eb81f7cbbb9a1cf18ffe98f7b31efc21cceccdcf"
