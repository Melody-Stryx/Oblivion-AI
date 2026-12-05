import threading
import time
import traceback
from pathlib import Path

import uvicorn
import webview


def main():
    config = uvicorn.Config(
        "app:app",
        host="127.0.0.1",
        port=8000,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    deadline = time.monotonic() + 30
    while not server.started and server_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.1)

    if not server.started:
        raise RuntimeError("The local chatbot server did not start within 30 seconds.")

    try:
        webview.create_window(
            "Oblivion AI",
            "http://127.0.0.1:8000",
            width=1000,
            height=760,
            min_size=(620, 480),
            background_color="#101018",
        )
        webview.start()
    finally:
        server.should_exit = True
        server_thread.join(timeout=10)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
