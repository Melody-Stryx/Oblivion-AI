import hashlib
import struct

from oblivion.assets import void_eye_jpeg_bytes


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Read width/height from a JPEG start-of-frame segment."""
    assert data[:2] == b"\xff\xd8"
    offset = 2
    while offset < len(data) - 9:
        assert data[offset] == 0xFF
        marker = data[offset + 1]
        length = struct.unpack(">H", data[offset + 2 : offset + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(
                ">HH", data[offset + 5 : offset + 9]
            )
            return width, height
        offset += 2 + length
    raise AssertionError("no JPEG start-of-frame segment found")


def test_void_eye_asset_is_original_jpeg():
    data = void_eye_jpeg_bytes()
    assert hashlib.sha256(data).hexdigest() == (
        "a2bce8efc11746cf219d02d582db026b18b2901729c"
        "0299e5f8ac8ae21dfbe99"
    )
    assert _jpeg_dimensions(data) == (300, 300)
