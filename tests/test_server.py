import io, threading, time
import numpy as np, pytest
from PIL import Image
from fastapi.testclient import TestClient
from app import presets, server
from app.ai import Engine
from test_core import photo

@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "STORE", tmp_path / "presets.json")
    monkeypatch.setattr(server, "SAMPLES", tmp_path)
    Image.fromarray(photo()).save(tmp_path / "a.jpg")
    return TestClient(server.app, base_url="http://127.0.0.1:8765")

def data(im=None, fmt="PNG", **kw):
    b = io.BytesIO(); Image.fromarray(photo() if im is None else im).save(b, fmt, **kw); return b.getvalue()

def open_it(api, raw=None, name="pic.png"):
    r = api.post("/api/open", files={"file": (name, raw or data())}); assert r.status_code == 200, r.text; return r.json()

def test_open_render_export(api):
    v = open_it(api); assert (v["width"], v["height"]) == (320, 240)
    r = api.post("/api/render", json={"version": v["version"], "params": {"exposure": 1}, "size": 160})
    assert Image.open(io.BytesIO(r.content)).size == (160, 120)
    for f in ("jpeg", "png", "webp", "tiff"):
        r = api.post("/api/export", json={"version": v["version"], "format": f}); assert Image.open(io.BytesIO(r.content)).size == (320, 240)
    assert "pic-edited.tiff" in r.headers["content-disposition"]

def test_rotated_transparent_and_grey(api):
    ex = Image.Exif(); ex[0x0112] = 6
    v = open_it(api, data(fmt="JPEG", exif=ex), "r.jpg"); assert (v["width"], v["height"]) == (240, 320)
    out = api.post("/api/export", json={"version": v["version"]}); assert Image.open(io.BytesIO(out.content)).getexif().get(0x0112) in (None, 1)
    b = io.BytesIO(); Image.new("LA", (64, 64), (0, 0)).save(b, "PNG"); v = open_it(api, b.getvalue())
    assert server.version(v["version"])["rgb"].min() == 255

def test_bad_input_is_explained(api):
    assert api.post("/api/open", files={"file": ("x.jpg", b"nope")}).status_code == 400
    assert api.post("/api/open", files={"file": ("x.cr2", b"nope")}).status_code == 400
    assert api.post("/api/render", json={"version": "gone"}).status_code == 410
    assert api.get("/api/sample", params={"name": "../app/ai.py"}).status_code == 404
    assert api.post("/api/recognise").status_code == 400

def test_other_websites_are_refused(api):
    assert api.get("/api/presets", headers={"origin": "https://evil.example"}).status_code == 403
    assert api.get("/api/presets", headers={"host": "evil.example"}).status_code == 403
    assert api.get("/api/presets", headers={"origin": "http://127.0.0.1:8765"}).status_code == 200

def test_presets_save_import_delete(api):
    assert api.post("/api/presets", json={"name": "x", "params": {}}).status_code == 400
    p = api.post("/api/presets", json={"name": "Mine", "params": {"contrast": 20}}).json()
    x = api.post("/api/presets/xmp", json={"name": "Mine", "params": p["params"]}).content
    q = api.post("/api/presets/import", files={"file": ("m.xmp", x)}).json(); assert q["name"] == "Mine" and q["params"] == {"contrast": 20}
    v = open_it(api); assert api.get(f"/api/thumb/{v['version']}/{p['id']}").status_code == 200
    assert api.delete("/api/presets/" + p["id"]).status_code == 200; assert api.delete("/api/presets/b-noir").status_code == 404
    assert api.post("/api/presets/import", files={"file": ("m.xmp", b"junk")}).status_code == 400

def test_recognise_reads_metadata_first(api):
    x = presets.to_xmp("Secret", {"contrast": 30, "temp": 12}).encode()
    r = api.post("/api/recognise", files={"reference": ("e.jpg", data(fmt="JPEG", xmp=x))}).json()
    assert r["how"] == "metadata" and r["name"] == "Secret" and r["params"] == {"contrast": 30, "temp": 12}

class Fake(Engine):
    """Paints the hole green, and remembers what it was shown."""
    def _run(self, pipe, prompt, seed, tick=None, image=None, mask_image=None, **kw):
        if tick: tick(1)
        self.seen, self.prompt = np.array(image), prompt; a = np.array(image); a[np.array(mask_image) > 127] = (0, 200, 0); return Image.fromarray(a)

@pytest.mark.parametrize("box", [(100, 80, 180, 160), (0, 0, 40, 40), (300, 220, 320, 240), (150, 100, 154, 104), (0, 0, 320, 240)])
@pytest.mark.parametrize("kind", ["remove", "replace"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_edits_change_only_the_selection(box, kind, dtype):
    im = photo().astype(dtype) * (257 if dtype == np.uint16 else 1); m = np.zeros((240, 320), np.uint8); x0, y0, x1, y1 = box; m[y0:y1, x0:x1] = 255
    e = Fake(); out = e.edit(kind, im, m, "a lamp"); assert out.shape == im.shape and out.dtype == im.dtype
    top = np.iinfo(dtype).max; mid = out[(y0 + y1) // 2, (x0 + x1) // 2] / top; assert mid[1] > .5 and mid[0] < .3
    far = np.ones((240, 320), bool); pad = 90 if kind == "remove" else 40; far[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = False
    assert (out[far] == im[far]).all(); assert "lamp" in e.prompt; e.edit("remove", im, m); assert "Only" not in e.prompt

def test_model_never_sees_the_removed_object():
    im = np.full((400, 600, 3), 200, np.uint8); im[150:250, 250:350] = (255, 0, 0); m = np.zeros((400, 600), np.uint8); m[150:250, 250:350] = 255
    e = Fake(); e.edit("remove", im, m); assert np.abs(e.seen.astype(int) - 200).max() < 8

def test_background_keeps_subject():
    im = np.full((400, 600, 3), 90, np.uint8); im[100:300, 200:400] = (220, 40, 40); m = np.full((400, 600), 255, np.uint8); m[100:300, 200:400] = 0
    out = Fake().edit("background", im, m, "a beach"); assert np.abs(out[130:270, 230:370].astype(int) - im[130:270, 230:370]).max() <= 1; assert out[20, 20, 1] > 150

def test_job_runs_and_reports(api, monkeypatch):
    fake = Fake(); fake.state = {"select": "ready", "generate": "ready"}; monkeypatch.setattr(server, "engine", fake)
    threading.Thread(target=server.worker, daemon=True).start(); v = open_it(api)["version"]
    m = np.zeros((240, 320, 3), np.uint8); post = lambda im, k="remove": api.post("/api/ai/" + k, data={"version_id": v, "variants": 2}, files={"mask": ("m.png", data(im))})
    assert post(m).status_code == 400; m[50:100, 50:100] = 255; assert post(m, "explode").status_code == 404
    jid = post(m).json()["job"]
    for _ in range(100):
        j = api.get("/api/job/" + jid).json()
        if j["status"] in ("done", "error"): break
        time.sleep(.05)
    assert j["status"] == "done", j; assert len(j["results"]) == 2; assert server.version(j["results"][0]["version"])["rgb"].shape == (240, 320, 3)

# ---------------------------------------------------------------- RAW files
def tiff(tags, after=b""):
    """A little-endian TIFF with one directory. tags: {id: (type, values)}; `after` follows it, and offset "after" points there."""
    import struct
    size = {1: "B", 2: "B", 3: "H", 4: "I", 5: "I", 7: "B", 10: "i"}
    fixed = 8 + 2 + 12 * len(tags) + 4
    extra = sum(len(v) * struct.calcsize(size[t]) + 1 for t, v in tags.values() if v != "after")
    head, body, room = b"", b"", b""
    for k, (t, v) in sorted(tags.items()):
        v = [fixed + extra + 64] if v == "after" else v
        raw = struct.pack("<" + size[t] * len(v), *v); n = len(v) // (2 if t in (5, 10) else 1)
        if len(raw) > 4:
            at = fixed + len(room); room += raw + b"\0" * (len(raw) % 2); raw = struct.pack("<I", at)
        head += struct.pack("<HHI", k, t, n) + raw.ljust(4, b"\0")
    out = struct.pack("<2sHIH", b"II", 42, 8, len(tags)) + head + struct.pack("<I", 0) + room
    return out.ljust(fixed + extra + 64, b"\0") + after

def text(s): return 2, list(s.encode() + b"\0")

def undecodable(turn=1, sizes=((160, 120), (1600, 1200)), noise=200_000):
    """Like a damaged Nikon file: pixels nobody can read, and JPEGs of the photo inside."""
    rng = np.random.default_rng(0); jpegs = b""
    for w, h in sizes:
        im = np.zeros((h, w, 3), np.uint8); im[:, :w // 2] = (220, 40, 40); im[:, w // 2:] = (40, 40, 220)
        jpegs += data(im, "JPEG", quality=92) + b"\0" * 7
    return tiff({0x0100: (4, [6048]), 0x0101: (4, [4032]), 0x0103: (3, [34713]), 0x010F: text("NIKON CORPORATION"), 0x0110: text("NIKON Z6_3"), 0x0112: (3, [turn])},
                b"\xff\xd8\xff" + rng.bytes(noise) + jpegs + rng.bytes(noise) + b"\xff\xd8\xff")

def test_unreadable_raw_opens_the_cameras_jpeg(api):
    v = open_it(api, undecodable(), "DSC_1.NEF")
    assert (v["width"], v["height"]) == (1600, 1200) and "1600 × 1200" in v["note"] and "damaged" in v["note"]
    v = open_it(api, undecodable(turn=6), "DSC_2.nef"); assert (v["width"], v["height"]) == (1200, 1600)      # camera held upright
    px = np.array(Image.open(io.BytesIO(api.post("/api/render", json={"version": v["version"], "size": 400}).content)))
    assert px[40, 150, 0] > 180 and px[360, 150, 2] > 180                                                       # turned the right way
    assert open_it(api)["note"] is None

def test_raw_without_a_usable_jpeg_says_so(api):
    r = api.post("/api/open", files={"file": ("x.nef", undecodable(sizes=((160, 120),)))})
    assert r.status_code == 400 and "lossless compressed" in r.json()["detail"]

def small_dng():
    h, w = 400, 600; cfa = np.full((h, w), 9000, "<u2"); cfa[:, w // 2:] = 30000
    dng = tiff({0x00FE: (4, [0]), 0x0100: (4, [w]), 0x0101: (4, [h]), 0x0102: (3, [16]), 0x0103: (3, [1]), 0x0106: (3, [32803]), 0x010F: text("Test"), 0x0110: text("Cam"),
                0x0111: (4, "after"), 0x0112: (3, [1]), 0x0115: (3, [1]), 0x0116: (4, [h]), 0x0117: (4, [cfa.nbytes]), 0x828D: (3, [2, 2]), 0x828E: (1, [0, 1, 1, 2]),
                0xC612: (1, [1, 4, 0, 0]), 0xC614: text("Test Cam"), 0xC61D: (4, [65535]), 0xC621: (10, [1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1]), 0xC628: (5, [1, 1, 1, 1, 1, 1])}, cfa.tobytes())
    return dng

def test_real_raw_is_developed_in_full_depth(api):
    v = open_it(api, small_dng(), "x.dng"); px = server.version(v["version"])["rgb"]
    assert v["note"] is None and px.dtype == np.uint16 and px[200, 500].mean() > 1.3 * px[200, 100].mean()

def test_raw_that_rawpy_refuses_goes_to_the_newer_reader(api, monkeypatch):
    import rawpy
    usual = server.decode(small_dng(), "x.dng")[0]
    def refuse(_): raise rawpy.LibRawFileUnsupportedError(b"Unsupported file format or not RAW file")
    monkeypatch.setattr(rawpy, "imread", refuse)
    v = open_it(api, small_dng(), "x.nef"); px = server.version(v["version"])["rgb"]
    assert v["note"] is None and px.dtype == np.uint16 and px.shape == usual.shape
    assert np.abs(px.astype(int) - usual).max() <= 4                                        # developed the same way
    monkeypatch.setattr(server, "RAWREAD", server.ROOT / "missing.exe"); assert server.newer_raw(small_dng()) is None
