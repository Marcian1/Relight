import numpy as np, pytest
from app import masks, presets, solve
from app.develop import to_array, to_tensor
from test_core import photo
from test_server import api, open_it

def blob(h=240, w=320):
    y, x = np.mgrid[0:h, 0:w]; return ((((x / w - .5) / .2) ** 2 + ((y / h - .55) / .3) ** 2) < 1).astype(np.float32)

LOOK = {"curve_b": [[0, 16], [128, 122], [255, 238]], "masks": [
    {"kind": "bitmap", "auto": "subject", "params": {"exposure": .7}},
    {"kind": "linear", "x0": .1, "y0": 0, "x1": .6, "y1": .5, "params": {"exposure": .6, "temp": 40}}]}

def test_solver_finds_curves_and_masks():
    im, who = photo(), blob(); after = to_array(masks.render(to_tensor(im), masks.resolve(LOOK, masks.put((who * 255).astype(np.uint8)))))
    r = solve.fit_look(im, after, who); p = r["params"]
    assert r["error"] < .25 * r["unedited"]; assert p["curve_b"][0][1] > 6
    subject = next(m for m in p["masks"] if m.get("auto") == "subject"); assert .4 < subject["params"]["exposure"] < 1; assert "bitmap" not in subject
    assert any(m["kind"] == "linear" and m["params"].get("exposure", 0) > .15 and m["params"].get("temp", 0) > 15 and m["x0"] < m["x1"] and m["y0"] < m["y1"] for m in p["masks"])

def test_no_masks_invented_for_plain_or_unchanged_photos():
    im = photo(); assert solve.fit_look(im, im, blob())["params"] == {}
    after = to_array(masks.render(to_tensor(im), presets.BUILTIN["Golden hour"])); assert "masks" not in solve.fit_look(im, after, blob())["params"]

def test_presets_keep_only_masks_that_fit_other_photos():
    painted = {"kind": "bitmap", "bitmap": "abc", "params": {"exposure": 1}}; idle = {"kind": "linear", "params": {}}
    got = presets.settings({"contrast": 10, "masks": [*LOOK["masks"], painted, idle, "junk"]}); assert [m["kind"] for m in got["masks"]] == ["bitmap", "linear"]; assert got["masks"][0]["auto"] == "subject" and "bitmap" not in got["masks"][0]

def test_saved_look_with_masks_round_trips(api, tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "STORE", tmp_path / "p.json"); v = open_it(api)["version"]
    p = api.post("/api/presets", json={"name": "Sunset", "params": LOOK}).json(); got = next(x for x in api.get("/api/presets").json() if x["id"] == p["id"]); assert len(got["params"]["masks"]) == 2
    assert api.get(f"/api/thumb/{v}/{p['id']}").status_code == 200; assert api.post("/api/subject", json={"version": v}).status_code == 503
