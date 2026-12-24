"""Starts the editor and opens the browser. Used by the .bat launchers."""
import json
import os
import socket
import urllib.request
import webbrowser


def running(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2) as r:
            return "recognise" in json.load(r)
    except Exception:
        return False


def free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def main():
    for port in range(8765, 8785):
        if free(port):
            break
        if running(port):
            print("Relight is already running, so I opened it in your browser.")
            webbrowser.open(f"http://127.0.0.1:{port}")
            return
    else:
        raise SystemExit("Relight could not find a free port. Restart the PC and try again.")
    os.environ["RELIGHT_OPEN"] = f"http://127.0.0.1:{port}"
    print(f"If no browser opens, go to http://127.0.0.1:{port}", flush=True)
    import uvicorn
    uvicorn.run("app.server:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
