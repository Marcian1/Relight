"""Builds ../Relight: a copy that runs on another Windows PC with nothing installed.

It carries its own Python. Big files are hard links, so the copy takes almost no extra disk space."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parent / "Relight"
MARK = "READ ME FIRST.txt"
README = """RELIGHT

1. If this is still a zip file: right-click it, choose Extract All, and open the extracted folder.
2. Double-click "Start Relight.bat". Your browser opens with the editor.
3. Keep the black window open while you edit. Close it to stop Relight.

Nothing needs installing, and your photos stay on your PC.

If Windows shows a blue "Windows protected your PC" box, it is because the file came
from the internet. Choose More info, then Run anyway.

WHAT YOU NEED
- Windows 10 or 11, 64-bit, and about 18 GB of free space (9 GB once you delete the zip).
- For Remove, Replace and Background: an NVIDIA RTX card with 8 GB of memory and an
  up-to-date driver (version 580 or newer, from nvidia.com). A 6 GB card may work.
- Without such a card, the sliders, masks, looks and look recognition still work,
  but selecting objects is slower.

LICENCES
Python (runtime\\LICENSE.txt). Python packages: see runtime\\Lib\\site-packages\\*.dist-info.
Models: huggingface.co/black-forest-labs/FLUX.2-klein-4B (Apache 2.0, 4-bit version by unsloth),
huggingface.co/facebook/sam2.1-hiera-small (Apache 2.0), huggingface.co/unsloth/Qwen3-4B-bnb-4bit.
Apache 2.0 text: www.apache.org/licenses/LICENSE-2.0
"""
VC = ["vcruntime140_threads.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "concrt140.dll", "vcomp140.dll"]


def put(src, dst, link):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def tree(src, dst, skip=(), link=False):
    """skip: names relative to src, e.g. 'torch/include'."""
    for folder, dirs, files in os.walk(src):
        rel = Path(folder).relative_to(src)
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".cache") and (rel / d).as_posix() not in skip]
        for f in files:
            if not f.endswith((".pyc", ".lib")):
                put(Path(folder) / f, dst / rel / f, link)


def main():
    if OUT.exists():
        if any(OUT.iterdir()) and not (OUT / MARK).exists():
            raise SystemExit(f"{OUT} already exists and was not made by this tool, so I left it alone. Rename or move it first.")
        print("Replacing the previous copy...", flush=True)
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / MARK).write_text(README, encoding="utf-8", newline="\r\n")

    print("Adding Python...", flush=True)
    base, run = Path(sys.base_prefix), OUT / "runtime"
    for f in [*base.glob("python*.exe"), *base.glob("python3*.dll"), *base.glob("vcruntime*.dll"), base / "LICENSE.txt"]:
        put(f, run / f.name, False)
    for f in VC:                                         # Microsoft's C++ runtime; a fresh PC may not have it
        put(Path(os.environ["SystemRoot"]) / "System32" / f, run / f, False)
    tree(base / "DLLs", run / "DLLs")
    tree(base / "Lib", run / "Lib", {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip"})
    # This file makes Python ignore every other Python and setting on the PC.
    (run / f"python3{sys.version_info.minor}._pth").write_text("Lib\nDLLs\nLib\\site-packages\n..\nimport site\n")

    print("Adding the libraries...", flush=True)
    tree(Path(sys.prefix) / "Lib" / "site-packages", run / "Lib" / "site-packages", {"pip", "pytest", "_pytest", "torch/include"}, True)

    print("Adding the AI models...", flush=True)
    tree(ROOT / "models", OUT / "models", {"looks/photos"}, True)

    print("Adding Relight...", flush=True)
    for d in ("app", "static", "samples", "tools"):
        tree(ROOT / d, OUT / d)
    if (ROOT / "presets.json").exists():
        put(ROOT / "presets.json", OUT / "presets.json", False)
    guide = (ROOT / "README.md").read_text(encoding="utf-8")
    for title in ("## Get it", "## Sharing without GitHub", "## Setting up again"):    # only useful where Relight is made
        if title in guide:
            i = guide.index(title)
            guide = guide[:i] + guide[guide.index("\n## ", i) + 1:]
    (OUT / "README.md").write_text(guide, encoding="utf-8")
    put(ROOT / "Start Relight.bat", OUT / "Start Relight.bat", False)

    print("Checking that it runs...", flush=True)
    env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "USERPROFILE") if k in os.environ}
    subprocess.run([run / "python.exe", "-B", "-c", "import app.server, diffusers, bitsandbytes, rawpy"], cwd=OUT, env=env, check=True, stderr=subprocess.DEVNULL)

    files = [p for p in OUT.rglob("*") if p.is_file()]
    print(f"\nDone: {OUT}\n{sum(p.stat().st_size for p in files) / 2**30:.1f} GB in {len(files)} files. Send this whole folder.")
    if len(sys.argv) < 2:
        os.startfile(OUT.parent)


if __name__ == "__main__":
    main()
