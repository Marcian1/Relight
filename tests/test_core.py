import numpy as np, pytest, torch
from app import looks, presets, solve
from app.develop import BANDS, SLIDERS, clean, develop, internal, to_array, to_tensor, tone_color

def photo(h=240, w=320):
    """A synthetic scene with gradients and every hue."""
    import cv2
    y, x = np.mgrid[0:h, 0:w]
    hsv = np.stack([x * 179 / w, 60 + 150 * np.abs(np.sin(y / 23)), 25 + 215 * y / h], -1).astype(np.uint8)
    return cv2.GaussianBlur(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), (5, 5), 0)

def test_no_edits_changes_nothing():
    im = photo(); assert np.abs(to_array(develop(to_tensor(im), {})).astype(int) - im).max() <= 1

@pytest.mark.parametrize("name", list(SLIDERS))
def test_every_slider_is_finite_and_does_something(name):
    lo, hi = SLIDERS[name]; x = to_tensor(photo())
    for v in {lo, hi} - {0}:
        p = {name: v}
        if name.endswith("_hue"): p[name.replace("hue", "sat")] = 60
        if name == "balance": p.update(shadow_hue=200, shadow_sat=60)
        if name == "grain_size": p["grain"] = 60
        if name in ("glow_spread", "glow_warmth"): p["glow"] = 60; x = develop(to_tensor(photo()), {"glow": 60}); y = develop(to_tensor(photo()), p); assert (y - x).abs().mean() > 1e-4; continue
        y = develop(x, p); assert torch.isfinite(y).all(); assert (y - x).abs().mean() > 1e-4

@pytest.mark.parametrize("name", ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "fade"])
def test_tone_sliders_never_invert_brightness(name):
    ramp = torch.linspace(0, 1, 512).expand(3, 1, -1)
    for v in SLIDERS[name]:
        assert (tone_color(ramp, internal({name: v}))[0, 0].diff() > -1e-4).all(), v

def test_preview_matches_export():
    import cv2
    im = cv2.resize(photo(), (1600, 1200), interpolation=cv2.INTER_CUBIC)
    p = {k: v for k, v in presets.BUILTIN["Vivid landscape"].items()} | {"vignette": -30}
    big = cv2.resize(to_array(develop(to_tensor(im), p)), (800, 600), interpolation=cv2.INTER_AREA)
    small = to_array(develop(to_tensor(cv2.resize(im, (800, 600), interpolation=cv2.INTER_AREA)), p))
    assert np.abs(big.astype(int) - small).mean() < 2.5

def test_clean_rejects_junk():
    assert clean({"exposure": "nan", "contrast": 9999, "evil": 1, "curve": "x", "temp": None}) == {"contrast": 100}

def test_xmp_round_trip():
    p = clean(dict(exposure=.5, contrast=20, temp=12, sat_blue=-30, hue_green=15, shadow_hue=210, shadow_sat=30, mid_hue=40, mid_sat=12, curve=[[0, 10], [128, 140], [255, 250]], curve_r=[[0, 0], [90, 80], [255, 255]], vignette=-20))
    name, back = presets.parse_xmp(presets.to_xmp('A & "B" <look>', p)); assert name == 'A & "B" <look>'; assert back == p

def test_xmp_lightroom_forms():
    x = '''<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:ProcessVersion="15.4" crs:ParametricDarks="+9" crs:ParametricLights="0" crs:Contrast2012="+15" crs:ConvertToGrayscale="False"><crs:Exposure2012>-0.40</crs:Exposure2012><crs:SaturationAdjustmentOrange>-12</crs:SaturationAdjustmentOrange></rdf:Description></rdf:RDF></x:xmpmeta>'''
    assert presets.parse_xmp(x)[1] == {"contrast": 15, "exposure": -.4, "sat_orange": -12}
    assert presets.embedded(b"\xff\xd8junk" + x.encode() + b"more")["params"]["exposure"] == -.4; assert presets.unsupported(x) == ["parametric curve"]
    assert presets.embedded(b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:ProcessVersion="15.4" crs:Contrast2012="0"/></rdf:RDF></x:xmpmeta>')["params"] == {}
    for bad in ("hello", '<!DOCTYPE a [<!ENTITY b "c">]><a/>'):
        with pytest.raises(ValueError): presets.parse_xmp(bad)

@pytest.mark.parametrize("name", ["Golden hour", "Teal & orange", "Noir", "Pastel", "Moody forest"])
def test_before_after_recovers_preset(name):
    im = photo(); p = presets.BUILTIN[name]
    after = to_array(develop(to_tensor(im), p))
    r = solve.fit_look(im, after); got, err, base = r["params"], r["error"], r["unedited"]
    assert err < base * .3, (err, base)
    assert name in [m["name"] for m in looks.similar(got, presets.library())[:2]]

def test_pair_must_match():
    with pytest.raises(ValueError): solve.fit_look(photo(), photo(320, 240))
