from __future__ import annotations

import io
import time

import mss
from PIL import Image, ImageChops, ImageDraw


class ScreenCapture:
    def __init__(self, max_width: int = 1024) -> None:
        self.max_width = max(320, max_width)


    def sequence_jpeg(self, duration: float = 2.5, fps: int = 30, max_keyframes: int = 6) -> bytes:
        """Capture a live sequence at the requested frame rate and return a contact sheet.

        Frames stay in memory. Lightweight thumbnail differencing selects meaningful
        visual changes; the vision model receives the sequence once per observation window.
        """
        duration = max(0.5, min(float(duration), 5.0))
        fps = max(1, min(int(fps), 60))
        interval = 1.0 / fps
        started = time.perf_counter()
        selected: list[tuple[float, Image.Image]] = []
        previous_small = None
        last_selected = -1.0
        frame_count = 0

        with mss.mss() as session:
            monitor = session.monitors[1]
            while True:
                frame_started = time.perf_counter()
                shot = session.grab(monitor)
                image = Image.frombytes("RGB", shot.size, shot.rgb)
                if image.width > self.max_width:
                    height = round(image.height * self.max_width / image.width)
                    image = image.resize((self.max_width, height), Image.Resampling.BILINEAR)
                elapsed = frame_started - started
                small = image.resize((160, max(1, round(image.height * 160 / image.width))),
                                     Image.Resampling.BILINEAR).convert("L")
                changed = False
                if previous_small is not None:
                    diff = ImageChops.difference(previous_small, small)
                    changed = sum(diff.resize((40, 23)).getdata()) / (40 * 23) >= 9.0
                if (not selected or (elapsed - last_selected >= 0.5)\n                        or (changed and elapsed - last_selected >= 0.18)):
                    selected.append((elapsed, image.copy()))
                    last_selected = elapsed
                    if len(selected) > max_keyframes:
                        selected.pop(1)
                previous_small = small
                frame_count += 1
                now = time.perf_counter()
                if now - started >= duration:
                    break
                delay = interval - (now - frame_started)
                if delay > 0:
                    time.sleep(delay)

        final_time = time.perf_counter() - started
        if not selected or final_time - selected[-1][0] > 0.08:
            with mss.mss() as session:
                shot = session.grab(session.monitors[1])
                image = Image.frombytes("RGB", shot.size, shot.rgb)
            if image.width > self.max_width:
                height = round(image.height * self.max_width / image.width)
                image = image.resize((self.max_width, height), Image.Resampling.BILINEAR)
            selected.append((final_time, image))
        selected = selected[-max_keyframes:]

        tile_width = min(self.max_width, 640)
        tile_height = max(1, round(selected[0][1].height * tile_width / selected[0][1].width))
        label_height = 28
        columns = min(3, len(selected))
        rows = (len(selected) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_width, rows * (tile_height + label_height)), "#10182b")
        draw = ImageDraw.Draw(sheet)
        for index, (timestamp, frame) in enumerate(selected):
            frame = frame.resize((tile_width, tile_height), Image.Resampling.BILINEAR)
            x = (index % columns) * tile_width
            y = (index // columns) * (tile_height + label_height)
            sheet.paste(frame, (x, y + label_height))
            draw.text((x + 8, y + 7), f"{timestamp:0.2f}s", fill="#e6ddff")
        output = io.BytesIO()
        sheet.save(output, format="JPEG", quality=72, optimize=True)
        return output.getvalue()

    def jpeg(self) -> bytes:
        # Capture only on demand. No frames are written to disk.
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
