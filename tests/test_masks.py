import io
import numpy as np, pytest, torch
from PIL import Image
from app import masks
from app.develop import develop, to_array, to_tensor
from test_core import photo
from test_server import api, data, open_it

UP = {"exposure": 1.5}
def diff(m, im=None):
    x = to_tensor(photo() if im is None else im); return (masks.render(x, {"masks": [m]}) - x).abs().mean(0).numpy()

def test_linear_fades_from_start_to_end():
    d = diff({"kind": "linear", "x0": .5, "y0": 0, "x1": .5, "y1": .5, "params": UP}, np.full((200, 300, 3), 90, np.uint8))
    assert d[2].mean() > .1 and d[120:].max() < 1e-4 and (np.diff(d.mean(1)) <= 1e-5).all()

def test_radial_inside_and_inverted():
    m = {"kind": "radial", "cx": .5, "cy": .5, "rx": .2, "ry": .2, "params": UP}; im = np.full((200, 300, 3), 90, np.uint8)
    d, e = diff(m, im), diff({**m, "invert": True}, im); assert d[100, 150] > .1 and d[5, 5] < 1e-4; assert e[100, 150] < 1e-4 and e[5, 5] > .1

def test_painted_mask_touches_only_its_area():
    b = np.zeros((120, 160), np.uint8); b[30:60, 40:80] = 255; d = diff({"kind": "bitmap", "bitmap": masks.put(b), "params": UP})
    assert d[70:110, 90:150].mean() > .02; d[55:125, 75:165] = 0; assert d.max() < 1e-5

@pytest.mark.parametrize("m", [{"kind": "bitmap", "bitmap": None}, {"kind": "bitmap", "bitmap": "gone", "invert": True}, {"kind": "colour"}, {"kind": "radial", "off": True}, {"kind": "nope"}, "junk", {"kind": "linear", "x0": "a", "params": []}])
def test_empty_hidden_or_broken_masks_do_nothing(m):
    if isinstance(m, dict) and "params" not in m: m = {**m, "params": UP}
    assert diff(m).max() < 1e-6

def test_brightness_and_colour_ranges():
    im = np.zeros((40, 80, 3), np.uint8); im[:, :40] = 40; im[:, 40:] = 200; d = diff({"kind": "luminance", "lo": .6, "hi": 1, "params": {"exposure": -1}}, im); assert d[:, :38].max() < 1e-4 and d[:, 42:].min() > .1
    im[:, :40] = (200, 40, 40); im[:, 40:] = (40, 60, 200); d = diff({"kind": "colour", "color": [200/255, 40/255, 40/255], "range": .4, "params": {"saturation": -100}}, im); assert d[:, :38].min() > .1 and d[:, 42:].max() < 1e-4

def test_full_mask_equals_global_edit():
    x = to_tensor(photo()); b = masks.put(np.full((60, 80), 255, np.uint8)); assert torch.allclose(masks.render(x, {"masks": [{"kind": "bitmap", "bitmap": b, "params": UP}]}), develop(x, UP), atol=1e-5)

def test_api_round_trip_and_export(api):
    v = open_it(api)["version"]; b = np.zeros((240, 320, 3), np.uint8); b[:, 160:] = 255
    bid = api.post("/api/mask", files={"mask": ("m.png", data(b))}).json()["bitmap"]; m = {"kind": "bitmap", "bitmap": bid, "params": UP}
    p = np.array(Image.open(io.BytesIO(api.post("/api/mask/preview", json={"version": v, "mask": m}).content))); assert p.shape == (240, 320) and p[:, :150].max() < 5 and p[:, 170:].min() > 250
    a = np.array(Image.open(io.BytesIO(api.post("/api/export", json={"version": v, "format": "png", "params": {"masks": [m]}}).content))).astype(int); im = photo().astype(int)
    assert np.abs(a[:, :150] - im[:, :150]).max() <= 1 and (a[:, 170:] - im[:, 170:]).mean() > 15
    c = api.post("/api/pick", json={"version": v, "x": .5, "y": .5}).json()["color"]; assert np.abs(np.array(c) * 255 - im[120, 160]).max() < 25
    assert api.post("/api/mask", files={"mask": ("m.png", b"junk")}).status_code == 400
    s = api.post("/api/presets", json={"name": "n", "params": {"contrast": 5, "masks": [m]}}).json(); assert s["params"] == {"contrast": 5}

def test_colour_range_tells_dark_red_from_black():
    im = np.zeros((40, 120, 3), np.uint8); im[:, :40] = (40, 8, 14); im[:, 40:80] = (12, 12, 13); im[:, 80:] = (90, 22, 34)
    a = masks.coverage(masks.tidy([{"kind": "colour", "color": [40/255, 8/255, 14/255], "range": .4}])[0], to_tensor(im, "cpu")).numpy()
    assert a[:, 2:38].min() > .9 and a[:, 42:78].max() < .1 and a[:, 82:].min() > .5
