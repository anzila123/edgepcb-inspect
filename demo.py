"""Menu for the laptop demo. Started by START_DEMO.bat; also works as `python demo.py`."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
CONFIG = HERE / "config_laptop.yaml"
MODELS = HERE / "models"
ENV = {**os.environ, "EDGEPCB_CONFIG": str(CONFIG), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}

MENU = """
  EdgePCB-Inspect
  ---------------------------------------------
  1  Inspect the saved test boards
  2  Inspect a board with the webcam
  3  Open the dashboard
  4  Measure the speed on this computer
  5  Open the folder with the marked images
  0  Quit
"""


def get_models() -> bool:
    if (MODELS / "best_fp32.onnx").exists():
        return True
    places = [HERE, HERE.parent, HERE.parent.parent, pathlib.Path.home() / "Downloads"]
    zips = [z for p in places if p.is_dir() for z in p.glob("pi_models*.zip")]
    if not zips:
        print("\n  pi_models.zip was not found.\n  Download it from Google Drive (edgepcb > models),"
              "\n  leave it in your Downloads folder, and start the demo again.")
        return False
    newest = max(zips, key=lambda z: z.stat().st_mtime)
    print("  Unpacking", newest)
    MODELS.mkdir(exist_ok=True)
    with zipfile.ZipFile(newest) as z:
        z.extractall(MODELS)
    return (MODELS / "best_fp32.onnx").exists()


def run(*args: str) -> None:
    """Run one of the scripts, show its output and keep a copy in last_run.txt."""
    with open(HERE / "last_run.txt", "a", encoding="utf-8") as log:
        log.write("\n>>> " + " ".join(args) + "\n")
        proc = subprocess.Popen([sys.executable, "-u", *args], cwd=HERE, env=ENV, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()


def open_folder(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "startfile"):
        os.startfile(path)  # Windows
    else:
        print("  Images are in", path)


def main() -> None:
    if not get_models():
        return
    while True:
        print(MENU)
        try:
            choice = input("  Type a number and press Enter: ").strip()
        except EOFError:
            return
        if choice == "1":
            run("inspector.py", "--config", str(CONFIG), "--source", str(MODELS / "test_boards"))
            if (HERE / "clean_boards").is_dir():
                run("inspector.py", "--config", str(CONFIG), "--source", str(HERE / "clean_boards"))
        elif choice == "2":
            print("  SPACE = inspect, Q = quit (click the camera window first)")
            run("inspector.py", "--config", str(CONFIG))
        elif choice == "3":
            print("  Your browser will open. Press Ctrl+C in this window to stop the dashboard.")
            run("-m", "streamlit", "run", "dashboard.py", "--browser.gatherUsageStats", "false",
                "--server.showEmailPrompt", "false")
        elif choice == "4":
            run("benchmark.py", "--name", "laptop")
        elif choice == "5":
            open_folder(HERE / "data" / "images")
        elif choice == "0":
            return


if __name__ == "__main__":
    main()
