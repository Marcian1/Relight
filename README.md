# Relight

A photo editor that runs on this computer. Nothing is uploaded.

**Start it:** double-click `Start Relight.bat`. The browser opens at http://127.0.0.1:8765.
The editor is usable straight away; the AI tools switch on once the image model has loaded.

## Get it

1. On GitHub choose **Code**, then **Download ZIP**. Right-click the zip, choose **Extract All**, and open the extracted folder.
2. Double-click `Start Relight.bat`. The first start downloads about 8 GB into the folder: Python, its libraries and the AI models, each from its official site. If it stops, start it again and it carries on. Later starts need no internet.

If Windows shows a blue "Windows protected your PC" box, choose **More info**, then **Run anyway**.

You need 64-bit Windows 10 or 11 and 13 GB of free space. Remove, Replace and Background also need an NVIDIA RTX card with 8 GB
(6 GB may work) and driver 580 or newer. Everything else works without one.

**Already have Relight?** Copy the new files over the old folder and choose **Replace**. Your saved looks and the big downloads stay.

## What it does

| Tool | How |
|---|---|
| Recognise a look | From an original and its edited version, works out sliders, RGB curves and masks. Also reads the settings inside a Lightroom export, or estimates a look from one photo |
| Looks | 19 built-in, your own, and Lightroom `.xmp` import and export. Saved looks keep gradients, range masks and the subject mask, which is found again on each photo |
| Adjust | Light, colour, curves, colour mixer, grading, effects, glow, bloom, halation, grain, detail. Never changes the original |
| Masks | Adjust one part of the photo: subject, object, brush, linear or radial gradient, brightness range, colour range. Each has 15 sliders of its own, and masks can be inverted, hidden or stacked |
| Remove | Click an object; the gap is rebuilt from its surroundings, along with nearby shadows and reflections. In busy scenes, say what is behind it |
| Replace | Describe a new object, or leave it empty for a different version of the same one, styled to suit the scene |
| Background | Keep the subject, describe a new setting |

Keys: `Ctrl+Z` / `Ctrl+Y` undo and redo, `\` before/after, `[` `]` brush size, `Space` + drag to pan, wheel to zoom, `Alt` + click to deselect.

## Good to know

- Look recognition from a single photo is an estimate, and can name a look on a photo that has none. A before/after pair or a Lightroom export is far more reliable.
- Looks solved from a pair match the result, not the exact sliders the photographer moved. Both photos must have the same framing. Masks and glow are not written to `.xmp` files.
- Painted and clicked masks belong to one photo, so saved looks leave them out.
- Removal works best where the background is simple. In cluttered scenes make 3 or 4 versions and pick one, or brush over the whole object first.
- "Find main subject" suits portraits and products. Click small or off-centre objects yourself.
- RAW files from many cameras are supported. Tested with real files from the Nikon Z6 III, Z8 and Z f, including High Efficiency (HE), which a small extra program in `tools/rawread` reads. If a RAW file still cannot be decoded, Relight opens the JPEG the camera saved inside it and says so.

## Test images

`samples/` is grouped by the tool each image suits, and shows up at the bottom of the editor. All were made on this computer.
Any `.jpg` or `.png` you add there shows up too.

## Sharing without GitHub

Double-click `Make Shareable Copy.bat`. It makes a folder called `Relight` next to this one, which runs on another
Windows PC with nothing installed. Send that folder, not this one: this one relies on Python being installed here.
Your saved looks go with it; `TestPicture` and `report.html` do not. Run it again after changing anything.

## Setting up again

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\download_models.py     (5.6 GB)
.venv\Scripts\python scripts\make_photos.py         (training photos for look recognition)
.venv\Scripts\python scripts\train_looks.py
```

Tests: `.venv\Scripts\python -m pytest`

## Models

FLUX.2 klein 4B, 4-bit (Apache 2.0) and SAM 2.1 small (Apache 2.0). Needs an NVIDIA RTX GPU with 8 GB and driver 580 or newer; edits also ran with memory capped at 5.2 GB, about what a 6 GB card has free.
