from __future__ import annotations

import io

import mss
from PIL import Image


class ScreenCapture:
    def __init__(self, max_width: int = 1024) -> None:
        self.max_width = max(320, int(max_width))

    def jpeg(self) -> bytes:
        # Capture is transient. Raw screenshots are never written to disk.
        with mss.mss() as session:
            monitor = session.monitors[1]
            shot = session.grab(monitor)
            image = Image.frombytes("RGB", shot.size, shot.rgb)
        if image.width > self.max_width:
            height = round(image.height * self.max_width / image.width)
            image = image.resize((self.max_width, height), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=60, optimize=True)
        return output.getvalue()
