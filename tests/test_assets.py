import hashlib
import struct

from oblivion.assets import void_eye_jpeg_bytes


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    assert data[:2] == b"\xff\xd8"
    offset = 2
    while offset < len(data) - 9:
        assert data[offset] == 0xFF
        marker = data[offset + 1]
        length = struct.unpack(">H", data[offset + 2:offset + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(
                ">HH", data[offset + 5:offset + 9]
            )
            return width, height
        offset += 2 + length
    raise AssertionError("no JPEG start-of-frame marker found")


def test_void_eye_asset_is_melodys_exact_jpeg():
    data = void_eye_jpeg_bytes()
    assert _jpeg_dimensions(data) == (1600, 900)
    assert hashlib.sha256(data).hexdigest() == "e98544ba7f1efcb7a1a27605f2fdc4eb20589a21fe982709d8c16c171210a51c"
