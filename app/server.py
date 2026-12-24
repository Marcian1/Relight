"""Local web server for the editor. Listens on this computer only."""
import io
import os
import queue
import re
import subprocess
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlparse

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageCms, ImageOps
from pydantic import BaseModel

from . import looks, masks, presets, solve
from .ai import DEVICE, Cancelled, Engine
from .develop import clean, to_array, to_tensor

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
RAWREAD = ROOT / "tools" / "rawread" / "rawread.exe"
RAW = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw"}
PROXY = 1600                         # masks and previews are exchanged at this size
MAX_BYTES, KEEP_BYTES = 400 * 2**20, 4 * 2**30
Image.MAX_IMAGE_PIXELS = 160_000_000


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=worker, daemon=True).start()
    if os.environ.get("RELIGHT_AI") == "off":
        engine.state = {"select": "error: switched off", "generate": "error: switched off"}
    else:
        threading.Thread(target=engine.load, daemon=True).start()
    if os.environ.get("RELIGHT_OPEN"):               # set by app/launch.py
        threading.Timer(1, webbrowser.open, [os.environ["RELIGHT_OPEN"]]).start()
    yield


app = FastAPI(title="Relight", lifespan=lifespan)
engine = Engine()
recogniser = looks.Recogniser()
lock = threading.Lock()
versions: "OrderedDict[str, dict]" = OrderedDict()   # every state of every open photo
proxies: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
jobs: dict = {}
todo: "queue.Queue[str]" = queue.Queue()


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Stop other websites from driving this server through the browser."""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0]
    origin = request.headers.get("origin")
    if host not in ("127.0.0.1", "localhost") or (origin and urlparse(origin).netloc != request.headers.get("host")):
        return JSONResponse({"detail": "Open the editor from this computer."}, 403)
    if int(request.headers.get("content-length") or 0) > MAX_BYTES:
        return JSONResponse({"detail": "That file is larger than 400 MB."}, 413)
    response = await call_next(request)
    if not request.url.path.startswith("/api/thumb"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def bad_value(_r, e):
    return JSONResponse({"detail": str(e)}, 400)


# ---------------------------------------------------------------- photos
class Tail(io.RawIOBase):
    """Reads `data` from `start` on, without copying it."""
    def __init__(self, data, start):
        self.view, self.at = memoryview(data)[start:], 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.at = max(0, offset + (0, self.at, len(self.view))[whence])
        return self.at

    def readinto(self, out):
        part = self.view[self.at:self.at + len(out)]
        out[:len(part)] = part
        self.at += len(part)
        return len(part)


def camera_jpeg(data: bytes):
    """The largest JPEG the camera stored inside a RAW file, turned the right way up, or None."""
    found, at = [], data.find(b"\xff\xd8\xff")
    while at >= 0:
        try:
            im = Image.open(io.BufferedReader(Tail(data, at)), formats=["JPEG"])
            if max(im.size) >= 1000:                        # smaller ones are thumbnails
                found.append((im.width * im.height, at, im))
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            pass                                            # RAW data that only looks like a JPEG
        at = data.find(b"\xff\xd8\xff", at + 3)
    for _, _, im in sorted(found, key=lambda f: -f[0]):
        try:
            im.load()
        except (OSError, SyntaxError):
            continue
        exif = im.getexif()
        if 0x0112 not in exif:                              # the turn is usually noted in the RAW file only
            try:
                outer = Image.Exif()
                outer.load(data[:2**20])
                exif[0x0112] = outer.get(0x0112, 1)
            except Exception:
                pass
        return im
    return None


def newer_raw(data: bytes):
    """Develops a RAW file with tools/rawread, a newer LibRaw than rawpy has. -> 16-bit pixels, or None if it cannot."""
    try:
        done = subprocess.run([str(RAWREAD)], input=data, capture_output=True, timeout=120,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):            # missing, or blocked by Windows
        return None
    head, _, pixels = done.stdout.partition(b"\n")
    if done.returncode or not head.startswith(b"RELIGHT-RAW "):
        return None
    w, h = map(int, head.split()[1:])
    if len(pixels) != w * h * 6:
        return None
    return np.frombuffer(pixels, np.uint16).reshape(h, w, 3).copy()


def decode(data: bytes, name: str):
    """-> pixels, EXIF bytes or None, a note for the person or None"""
    note = camera = None
    if Path(name).suffix.lower() in RAW:
        import rawpy
        try:
            with rawpy.imread(io.BytesIO(data)) as r:
                return r.postprocess(use_camera_wb=True, output_bps=16, no_auto_bright=False), None, None
        except rawpy.LibRawError as e:
            rgb = newer_raw(data)
            if rgb is not None:
                return rgb, None, None
            camera = camera_jpeg(data)
            why = "It may be damaged, or use a format Relight does not know yet."
            if camera is None:
                raise ValueError(f"This RAW file could not be decoded. {why} "
                                 "Shoot in lossless compressed, or convert the file to DNG first.") from e
            note = (f"This RAW file could not be decoded. {why} I opened the JPEG your camera saved inside it "
                    f"({camera.width} × {camera.height}). Very bright and dark areas have less to recover than in the RAW.")
    try:
        im = camera or Image.open(io.BytesIO(data))
        exif = im.getexif()
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im)
        if icc:
            try:
                im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError, ValueError):
                pass
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        exif.pop(0x0112, None)
        return np.array(im.convert("RGB")), exif.tobytes() or None, note
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError("This file is not a photo I can open. Try JPEG, PNG, TIFF, WebP or RAW.") from e


def add_version(rgb, **meta):
    vid = uuid.uuid4().hex[:12]
    with lock:
        versions[vid] = {"rgb": rgb, **meta}
        while len(versions) > 2 and sum(v["rgb"].nbytes for v in versions.values()) > KEEP_BYTES:
            versions.popitem(last=False)
    return vid


def version(vid):
    with lock:
        v = versions.get(vid)
        if v:
            versions.move_to_end(vid)
    if not v:
        raise HTTPException(410, "This photo is no longer open. Open it again.")
    return v


def eight(rgb):
    return (rgb >> 8).astype(np.uint8) if rgb.dtype == np.uint16 else rgb


def shrink(rgb, size):
    s = size / max(rgb.shape[:2])
    return rgb if s >= 1 else cv2.resize(rgb, (max(1, round(rgb.shape[1] * s)), max(1, round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA)


def proxy(vid, size):
    # Thumbnails, and previews while the GPU is generating, are quicker on the processor.
    device = "cpu" if size <= 300 or (engine.gpu.locked() and size <= 2000) else DEVICE
    key = (vid, size, device)
    with lock:
        t = proxies.get(key)
        if t is not None:
            proxies.move_to_end(key)
            return t
    t = to_tensor(shrink(version(vid)["rgb"], size), device)
    with lock:
        proxies[key] = t
        while sum(p.numel() for p in proxies.values()) * 4 > 350 * 2**20 and len(proxies) > 1:
            proxies.popitem(last=False)
    return t


def render(x, params):
    try:
        return to_array(masks.render(x, params))
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return to_array(masks.render(x.cpu(), params))


def jpeg(rgb, q=90):
    return Response(cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes(), media_type="image/jpeg")


def opened(data, name):
    rgb, exif, note = decode(data, name)
    if min(rgb.shape[:2]) < 32:
        raise ValueError("This photo is too small to edit.")
    vid = add_version(rgb, name=Path(name).stem[:80], exif=exif)
    return {"version": vid, "width": rgb.shape[1], "height": rgb.shape[0], "name": name, "embedded": presets.embedded(data), "note": note}


@app.get("/api/status")
def status():
    return {"ai": engine.state, "recognise": recogniser.ready, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None}


@app.get("/api/samples")
def samples():
    return sorted(p.relative_to(SAMPLES).as_posix() for p in SAMPLES.rglob("*") if p.suffix.lower() in (".jpg", ".png") and not p.parent.name.startswith("_"))


def sample_path(name):
    if name not in samples():
        raise HTTPException(404, "Sample not found")
    return SAMPLES / name


@app.get("/api/sample")
def sample(name: str, thumb: bool = False):
    p = sample_path(name)
    return jpeg(shrink(np.array(Image.open(p).convert("RGB")), 240), 82) if thumb else FileResponse(p)


@app.post("/api/open")
def open_photo(file: UploadFile = File(...)):
    return opened(file.file.read(), file.filename or "photo.jpg")


@app.post("/api/open-sample")
def open_sample(name: str):
    return opened(sample_path(name).read_bytes(), name)


class RenderIn(BaseModel):
    version: str
    params: dict = {}
    size: int = PROXY


@app.post("/api/render")
def render_preview(r: RenderIn):
    return jpeg(render(proxy(r.version, min(max(r.size, 64), 4096)), r.params), 91)


# ---------------------------------------------------------------- masks
@app.post("/api/mask")
def store_mask(mask: UploadFile = File(...)):
    return {"bitmap": masks.put(masks.decode(mask.file.read()))}


class MaskIn(BaseModel):
    version: str
    mask: dict


@app.post("/api/mask/preview")
def mask_preview(r: MaskIn):
    """The area a mask covers, as a grey picture for the overlay."""
    m = masks.tidy([{**r.mask, "off": False}])
    if not m:
        raise ValueError("Unknown kind of mask.")
    a = masks.coverage(m[0], proxy(r.version, 1000))
    return Response(cv2.imencode(".png", (a * 255).byte().cpu().numpy())[1].tobytes(), media_type="image/png")


class PickIn(BaseModel):
    version: str
    x: float
    y: float


@app.post("/api/pick")
def pick_colour(r: PickIn):
    rgb = eight(shrink(version(r.version)["rgb"], 1000))
    x, y = (min(max(int(v * n), 0), n - 1) for v, n in ((r.x, rgb.shape[1]), (r.y, rgb.shape[0])))
    return {"color": (rgb[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3).mean(0) / 255).round(4).tolist()}


class ExportIn(RenderIn):
    size: int = 0
    format: str = "jpeg"
    quality: int = 92


@app.post("/api/export")
def export(r: ExportIn):
    v = version(r.version)
    rgb = shrink(v["rgb"], r.size) if r.size else v["rgb"]
    big = rgb.shape[0] * rgb.shape[1] > 12e6
    im = Image.fromarray(render(to_tensor(rgb, "cpu" if big else DEVICE), r.params))
    fmt = r.format if r.format in ("jpeg", "png", "tiff", "webp") else "jpeg"
    kw = {"jpeg": dict(quality=min(max(r.quality, 40), 100), subsampling=0), "webp": dict(quality=min(max(r.quality, 40), 100)), "tiff": dict(compression="tiff_lzw")}.get(fmt, {})
    if v.get("exif") and fmt != "tiff":
        kw["exif"] = v["exif"]
    buf = io.BytesIO()
    im.save(buf, fmt.upper(), **kw)
    name = f"{v['name']}-edited.{'jpg' if fmt == 'jpeg' else fmt}"
    return Response(buf.getvalue(), media_type=f"image/{fmt}", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


# ---------------------------------------------------------------- presets
class PresetIn(BaseModel):
    name: str
    params: dict


@app.get("/api/presets")
def list_presets():
    return presets.library()


@app.post("/api/presets")
def save_preset(p: PresetIn):
    if not presets.settings(p.params):
        raise ValueError("Nothing to save yet: every slider is at zero.")
    return presets.save(p.name, p.params)


@app.post("/api/presets/import")
def import_preset(file: UploadFile = File(...)):
    name, params = presets.parse_xmp(file.file.read(5_000_000).decode("utf-8-sig", "replace"))
    if not params:
        raise ValueError("This .xmp has no settings I can use.")
    return presets.save(name or Path(file.filename or "Imported").stem, params)


@app.delete("/api/presets/{pid}")
def delete_preset(pid: str):
    if not presets.delete(pid):
        raise HTTPException(404, "Only your own presets can be deleted.")
    return {"ok": True}


@app.post("/api/presets/xmp")
def preset_xmp(p: PresetIn):
    safe = re.sub(r"[^\w\- ]+", "", p.name).strip() or "look"
    return Response(presets.to_xmp(p.name, p.params), media_type="application/octet-stream", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(safe)}.xmp"})


def subject_of(vid, wait=True):
    """The main subject of an open photo, as a stored mask. Found once, then remembered."""
    v = version(vid)
    if v.get("subject") and masks.bitmap(v["subject"]) is not None:
        return v["subject"]
    if engine.state["select"] != "ready" or (not wait and engine.gpu.locked()):
        return None
    m = engine.subject(vid, eight(shrink(v["rgb"], PROXY)))
    v["subject"] = masks.put((m * 255).astype(np.uint8))
    return v["subject"]


class VersionIn(BaseModel):
    version: str


@app.post("/api/subject")
def find_subject(r: VersionIn):
    found = subject_of(r.version)
    if not found:
        raise HTTPException(503, "The selection model is still loading.")
    return {"bitmap": found}


@app.get("/api/thumb/{vid}/{pid}")
def thumb(vid: str, pid: str):
    p = presets.get(pid)
    if not p:
        raise HTTPException(404, "Preset not found")
    out = jpeg(render(proxy(vid, 256), masks.resolve(p["params"], subject_of(vid, wait=False) if p["params"].get("masks") else None)), 84)
    out.headers["Cache-Control"] = "max-age=3600"
    return out


@app.post("/api/recognise")
def recognise(reference: UploadFile | None = File(None), before: UploadFile | None = File(None), reference_sample: str = Form(""), before_sample: str = Form(""), current: str = Form("")):
    """Identify the look on a photo. Best evidence first: metadata, then a before/after pair, then the pixels."""
    def load(up, name):
        if up:
            data = up.file.read()
            return decode(data, up.filename or "x.jpg")[0], presets.embedded(data)
        if name:
            data = sample_path(name).read_bytes()
            return decode(data, name)[0], presets.embedded(data)
        return None, None
    ref, meta = load(reference, reference_sample)
    if ref is None and current:
        ref = version(current)["rgb"]
    if ref is None:
        raise ValueError("Add a photo to recognise.")
    ref, lib = eight(ref), presets.library()
    first, _ = load(before, before_sample)
    if meta and (first is None or (meta["params"] and "masks" not in meta["skipped"])):
        return {"how": "metadata", "name": meta["name"], "params": meta["params"], "skipped": meta["skipped"], "matches": looks.similar(meta["params"], lib) if meta["params"] else []}
    if first is not None:
        first, who = eight(first), None
        if engine.state["select"] == "ready":
            who = engine.subject("pair-" + uuid.uuid4().hex, shrink(first, PROXY))
        r = solve.fit_look(first, ref, who)
        return {"how": "pair", "params": r["params"], "fit": round(max(0, 1 - r["error"] / max(r["unedited"], 1e-4)), 3), "changed": r["unedited"] > .008, "matches": looks.similar(r["params"], lib)}
    if not recogniser.ready:
        raise ValueError("The recogniser has not been trained yet. Run scripts/train_looks.py.")
    return {"how": "estimate", "params": recogniser.estimate(ref), "matches": recogniser.rank(ref, lib)[:5]}


# ---------------------------------------------------------------- AI
class SegmentIn(BaseModel):
    version: str
    points: list[list[float]] = []           # x, y as fractions of the photo
    labels: list[int] = []
    box: list[float] | None = None
    level: int | None = None                 # 0 part .. 2 whole
    subject: bool = False                    # find the main subject, no click needed


@app.post("/api/segment")
def segment(s: SegmentIn):
    if engine.state["select"] != "ready":
        raise HTTPException(503, "The selection model is still loading.")
    if not (s.points or s.box or s.subject):
        raise ValueError("Click something to select it.")
    rgb = eight(shrink(version(s.version)["rgb"], PROXY))
    h, w = rgb.shape[:2]
    m, level = (engine.subject(s.version, rgb), 2) if s.subject else engine.segment(s.version, rgb, [[x * w, y * h] for x, y in s.points], s.labels, [s.box[0] * w, s.box[1] * h, s.box[2] * w, s.box[3] * h] if s.box else None, s.level)
    return Response(cv2.imencode(".png", (m * 255).astype(np.uint8))[1].tobytes(), media_type="image/png", headers={"X-Level": str(level)})


@app.post("/api/ai/{kind}")
def start(kind: str, version_id: str = Form(...), mask: UploadFile = File(...), prompt: str = Form(""), variants: int = Form(1), seed: int = Form(0)):
    if kind not in ("remove", "replace", "background"):
        raise HTTPException(404, "Unknown tool")
    if engine.state["generate"] != "ready":
        raise HTTPException(503, "The image model is still loading.")
    version(version_id)
    m = cv2.imdecode(np.frombuffer(mask.file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None or m.max() < 128:
        raise ValueError("Select something in the photo first.")
    jid = uuid.uuid4().hex[:12]
    for old in list(jobs)[:-20]:
        jobs.pop(old, None)
    jobs[jid] = {"kind": kind, "version": version_id, "mask": m, "prompt": prompt.strip()[:600], "variants": min(max(variants, 1), 4), "seed": seed, "status": "queued", "progress": 0.0, "results": [], "cancel": False, "error": None}
    todo.put(jid)
    return {"job": jid}


@app.get("/api/job/{jid}")
def job(jid: str):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Job not found")
    return {k: j[k] for k in ("status", "progress", "results", "error", "variants")}


@app.post("/api/job/{jid}/cancel")
def cancel(jid: str):
    if jid in jobs:
        jobs[jid]["cancel"] = True
    return {"ok": True}


def worker():
    while True:
        j = jobs.get(todo.get())
        if not j or j["cancel"]:
            continue
        j["status"] = "running"
        try:
            v = version(j["version"])
            for i in range(j["variants"]):
                def tick(f, i=i):
                    if j["cancel"]:
                        raise Cancelled
                    j["progress"] = (i + f * .95) / j["variants"]
                t = time.time()
                out = engine.edit(j["kind"], v["rgb"], j["mask"], j["prompt"], j["seed"] + i, tick)
                j["results"].append({"version": add_version(out, name=v["name"], exif=v.get("exif")), "seconds": round(time.time() - t, 1)})
                j["progress"] = (i + 1) / j["variants"]
            j["status"] = "done"
        except Cancelled:
            j["status"] = "cancelled"
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            j.update(status="error", error="The GPU ran out of memory. Close other apps that use it and try again.")
        except HTTPException as e:
            j.update(status="error", error=e.detail)
        except Exception as e:
            j.update(status="error", error=f"{type(e).__name__}: {e}")
        finally:
            j["mask"] = None


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
