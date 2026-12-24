"""The develop engine: every slider, as differentiable torch code.

One implementation serves the live preview, full-size export and the look
recogniser (which needs gradients to solve for slider values).
Images are float tensors shaped (3, H, W), sRGB-encoded, 0..1.
"""
import colorsys
import math

import numpy as np
import torch
import torch.nn.functional as F

BANDS = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]
BAND_HUES = [29.0, 58.0, 105.0, 142.0, 195.0, 258.0, 300.0, 345.0]  # OKLCh degrees

SLIDERS = {  # name: (min, max)
    "exposure": (-4, 4), "contrast": (-100, 100), "highlights": (-100, 100), "shadows": (-100, 100),
    "whites": (-100, 100), "blacks": (-100, 100), "temp": (-100, 100), "tint": (-100, 100),
    "vibrance": (-100, 100), "saturation": (-100, 100), "fade": (0, 100),
    "texture": (-100, 100), "clarity": (-100, 100), "dehaze": (-100, 100),
    "sharpen": (0, 100), "denoise": (0, 100), "vignette": (-100, 100), "grain": (0, 100), "grain_size": (-100, 100),
    "glow": (0, 100), "bloom": (0, 100), "halation": (0, 100), "glow_spread": (-100, 100), "glow_warmth": (-100, 100),
    "shadow_hue": (0, 360), "shadow_sat": (0, 100), "mid_hue": (0, 360), "mid_sat": (0, 100),
    "high_hue": (0, 360), "high_sat": (0, 100), "balance": (-100, 100),
    **{f"{k}_{b}": (-100, 100) for k in ("hue", "sat", "lum") for b in BANDS},
}
FINISH = ("glow", "bloom", "halation", "glow_spread", "glow_warmth", "vignette", "grain", "grain_size")     # laid over everything, masks included
CURVES = ("curve", "curve_r", "curve_g", "curve_b")


def clean(params):
    """Keep only known, finite, in-range, non-zero settings."""
    out = {}
    for k, v in (params or {}).items():
        if k in SLIDERS:
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                v = min(max(v, SLIDERS[k][0]), SLIDERS[k][1])
                if v:
                    out[k] = round(v, 3)
        elif k in CURVES and isinstance(v, (list, tuple)):
            try:
                pts = sorted({min(max(float(x), 0), 255): min(max(float(y), 0), 255) for x, y in v}.items())
            except (TypeError, ValueError):
                continue
            if len(pts) >= 2 and pts != [(0, 0), (255, 255)]:
                out[k] = [list(p) for p in pts]
        elif k == "bw" and v:
            out[k] = True
    return out


# ---------------------------------------------------------------- colour maths
def to_linear(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-6) ** 2.4)


def to_srgb(x):
    x = x.clamp_min(0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-6) ** (1 / 2.4) - 0.055)


def _mix(m, x):
    return torch.stack([m[i][0] * x[0] + m[i][1] * x[1] + m[i][2] * x[2] for i in range(3)])


_M1 = ((.4122214708, .5363325363, .0514459929), (.2119034982, .6806995451, .1073969566), (.0883024619, .2817188376, .6299787005))
_M2 = ((.2104542553, .7936177850, -.0040720468), (1.9779984951, -2.4285922050, .4505937099), (.0259040371, .7827717662, -.8086757660))
_M2I = ((1., .3963377774, .2158037573), (1., -.1055613458, -.0638541728), (1., -.0894841775, -1.2914855480))
_M1I = ((4.0767416621, -3.3077115913, .2309699292), (-1.2684380046, 2.6097574011, -.3413193965), (-.0041960863, -.7034186147, 1.7076147010))


def to_oklab(srgb):
    return _mix(_M2, _mix(_M1, to_linear(srgb)).clamp_min(1e-7) ** (1 / 3))


def from_oklab(lab):
    return to_srgb(_mix(_M1I, _mix(_M2I, lab) ** 3)).clamp(0, 1)


def luma(x):
    return .2126 * x[0] + .7152 * x[1] + .0722 * x[2]


def _smooth(x, a, b):
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t * t * (3 - 2 * t)


_HUES = np.array([math.degrees(math.atan2(*(to_oklab(torch.tensor(colorsys.hsv_to_rgb(h / 360, 1, 1), dtype=torch.float64))[[2, 1]].tolist()))) % 360
                  for h in range(360)])


def wheel_to_ok(h):
    """Colour-wheel hue (what the UI and Lightroom use) -> perceptual hue."""
    return float(_HUES[int(round(h)) % 360])


def ok_to_wheel(h):
    return float(np.argmin(np.abs((_HUES - h + 180) % 360 - 180)))


# ---------------------------------------------------------------- spatial tools
def _blur(x, r):
    """Fast near-gaussian blur: downsample, box blur twice, upsample. x: (C,H,W)"""
    h, w = x.shape[-2:]
    s = max(1, int(r // 4))
    y = x[None]
    if s > 1:
        y = F.interpolate(y, size=(max(1, h // s), max(1, w // s)), mode="area")
    k = max(1, int(round(r / s)))
    k = min(k, (min(y.shape[-2:]) - 1))
    if k >= 1:
        for _ in range(2):
            y = F.avg_pool2d(F.pad(y, (k,) * 4, mode="replicate"), 2 * k + 1, 1)
    if y.shape[-2:] != (h, w):
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
    return y[0]


def _guided(l, r, eps):
    """Edge-aware smoothing of a (H,W) plane."""
    l = l[None]
    m = _blur(l, r)
    var = (_blur(l * l, r) - m * m).clamp_min(0)
    a = var / (var + eps)
    return (_blur(a, r) * l + _blur(m * (1 - a), r))[0]


def curve_lut(points):
    """Monotone cubic through the control points -> 256 entries, 0..1."""
    pts = np.array(points, float)
    x, y = pts[:, 0], pts[:, 1]
    d = np.diff(y) / np.maximum(np.diff(x), 1e-6)
    m = np.concatenate([[d[0]], (d[1:] + d[:-1]) / 2, [d[-1]]])
    for i, s in enumerate(d):
        if s == 0:
            m[i] = m[i + 1] = 0
        else:
            q = math.hypot(m[i] / s, m[i + 1] / s)
            if q > 3:
                m[i], m[i + 1] = 3 * m[i] / q, 3 * m[i + 1] / q
    g = np.arange(256.0)
    i = np.clip(np.searchsorted(x, g, side="right") - 1, 0, len(d) - 1)
    h = np.maximum(x[i + 1] - x[i], 1e-6)
    t = np.clip((g - x[i]) / h, 0, 1)
    v = ((2*t**3 - 3*t**2 + 1) * y[i] + (t**3 - 2*t**2 + t) * h * m[i] + (-2*t**3 + 3*t**2) * y[i+1] + (t**3 - t**2) * h * m[i+1])
    return np.clip(v, 0, 255) / 255


def _apply_lut(x, lut):
    p = x.clamp(0, 1) * 255
    i = p.floor().clamp(0, 254).long()
    f = p - i
    return lut[i] * (1 - f) + lut[i + 1] * f


# ---------------------------------------------------------------- pipeline
def tone_color(x, p, base=None):
    """All per-pixel adjustments. `p` holds floats or scalar tensors (sliders / 100)."""
    g = lambda k: p.get(k, 0.0)
    on = lambda *ks: any(torch.is_tensor(p.get(k)) or p.get(k) for k in ks)

    if on("exposure", "temp", "tint"):
        lin = to_linear(x)
        t, n, ev = g("temp"), g("tint"), g("exposure")
        gains = [2.0 ** (.55 * t + .12 * n), 2.0 ** (-.35 * n), 2.0 ** (-.75 * t + .12 * n)]
        norm = .2126 * gains[0] + .7152 * gains[1] + .0722 * gains[2]
        lin = torch.stack([lin[i] * gains[i] / norm for i in range(3)]) * 2.0 ** ev
        evt = torch.as_tensor(ev, dtype=x.dtype, device=x.device)
        room = (.3 * evt.clamp(0, 1)).clamp_min(1e-3)       # brightening rolls highlights off instead of clipping
        knee = 1 - room
        lin = torch.where(lin > knee, knee + room * (1 - torch.exp(-(lin - knee).clamp_min(0) / room)), lin)
        x = to_srgb(lin).clamp(0, 1)

    if on("highlights", "shadows", "whites", "blacks"):
        l = luma(x)
        b = (l if base is None else base(l)).clamp(0, 1)
        amt = lambda k, up, down: torch.where(torch.as_tensor(g(k)) > 0, torch.as_tensor(g(k)) * up, torch.as_tensor(g(k)) * down).to(x.device)
        d = (amt("shadows", 2.2, .9) * b * (1 - b) ** 3 + amt("highlights", .9, 2.2) * (1 - b) * b ** 3
             + g("whites") * .2 * b ** 3 + g("blacks") * .15 * (1 - b) ** 6)
        l2 = (l + d).clamp(0, 1.2)
        x = (.8 * x * ((l2 + .02) / (l + .02)) + .2 * (x + (l2 - l))).clamp(0, 1)

    if on("contrast"):
        x = (x + g("contrast") * .9 * x * (1 - x) * (2 * x - 1)).clamp(0, 1)

    for i, k in enumerate(("curve_r", "curve_g", "curve_b")):
        if k in p:
            x = torch.stack([_apply_lut(x[j], p[k]) if j == i else x[j] for j in range(3)])
    if "curve" in p:
        x = _apply_lut(x, p["curve"])

    hsl = [f"{k}_{b}" for k in ("hue", "sat", "lum") for b in BANDS]
    if on("vibrance", "saturation", "bw", "sh_a", "sh_b", "mid_a", "mid_b", "hi_a", "hi_b", *hsl):
        L, a, b = to_oklab(x)
        if on("vibrance", "saturation", *hsl):
            c = torch.sqrt(a * a + b * b + 1e-9)
            hue = torch.rad2deg(torch.atan2(b, a)) % 360
            colored = _smooth(c, .01, .06)
            mult, shift, lift = 1.0, 0.0, 0.0
            if on(*hsl):
                mids = torch.tensor(BAND_HUES, device=x.device)
                i = (torch.bucketize(hue.detach().contiguous(), mids, right=True) - 1) % 8
                f = ((hue - mids[i]) % 360) / ((mids[(i + 1) % 8] - mids[i]) % 360)
                def band(kind):
                    """Each pixel's setting, blended between its two nearest colour bands."""
                    v = [torch.as_tensor(g(f"{kind}_{n}"), dtype=x.dtype, device=x.device) for n in BANDS]
                    v = torch.stack(torch.broadcast_tensors(*v))
                    at = (lambda j: v[j]) if v.dim() == 1 else (lambda j: torch.gather(v[..., 0].T, 1, j))
                    return (at(i) * (1 - f) + at((i + 1) % 8) * f) * colored
                shift, mult, lift = band("hue") * 30, 1 + band("sat"), band("lum") * .16
            skin = (1 - ((hue - 55 + 180) % 360 - 180).abs() / 35).clamp(0, 1)
            mult = mult * (1 + g("vibrance") * .9 * (1 - (c / .28).clamp(0, 1)) * (1 - .5 * skin)) * (1 + g("saturation"))
            mult = torch.as_tensor(mult).clamp_min(0)
            if on(*[f"hue_{n}" for n in BANDS]):
                r = torch.deg2rad(torch.as_tensor(shift))
                a, b = a * torch.cos(r) - b * torch.sin(r), a * torch.sin(r) + b * torch.cos(r)
            a, b, L = a * mult, b * mult, (L + lift).clamp(0, 1)
        if on("bw"):
            a, b = a * (1 - g("bw")), b * (1 - g("bw"))
        if on("sh_a", "sh_b", "mid_a", "mid_b", "hi_a", "hi_b"):
            m = (L + g("balance") * .2).clamp(0, 1)
            ws, wh = (1 - m) ** 2 * (.35 + .65 * _smooth(L, 0, .25)), m ** 2 * (1 - .6 * _smooth(L, .85, 1))
            wm = 4 * m * (1 - m) * .6
            a = a + .16 * (ws * g("sh_a") + wm * g("mid_a") + wh * g("hi_a"))
            b = b + .16 * (ws * g("sh_b") + wm * g("mid_b") + wh * g("hi_b"))
        x = from_oklab(torch.stack([L, a, b]))

    if on("fade"):
        x = x + g("fade") * .22 * (1 - x) ** 2
    return x.clamp(0, 1)


def internal(params, device="cpu"):
    """UI settings -> the 0..1 scaled values tone_color works with."""
    p = {}
    for k, v in clean(params).items():
        if k in CURVES:
            p[k] = torch.tensor(curve_lut(v), dtype=torch.float32, device=device)
        elif k == "bw":
            p[k] = 1.0
        elif k == "exposure":
            p[k] = v
        elif k.endswith("_hue"):
            continue
        else:
            p[k] = v / 100
    for ui, core in (("shadow", "sh"), ("mid", "mid"), ("high", "hi")):
        s = p.pop(f"{ui}_sat", 0)
        if s:
            h = math.radians(wheel_to_ok(params.get(f"{ui}_hue", 0)))
            p[f"{core}_a"], p[f"{core}_b"] = s * math.cos(h), s * math.sin(h)
    return p


def _light(x, p, size):
    """Light spilling the way it does in a lens or on film. Works on linear light, so bright areas spread most.

    glow: a soft veil over the whole photo. bloom: bright areas shine outwards.
    halation: the red-orange fringe film shows around highlights."""
    r = size * .022 * 2 ** (1.4 * p.get("glow_spread", 0))
    warm = p.get("glow_warmth", 0)
    tint = torch.tensor([1 + .28 * warm, 1 + .02 * warm, 1 - .45 * warm], device=x.device)[:, None, None]
    lin = to_linear(x)
    if p.get("glow"):
        soft = to_linear(_blur(x, r))
        lin = lin + p["glow"] * 1.1 * (1 - lin) * soft * tint * (.25 + .75 * luma(soft).sqrt())
        lin = lin * (1 - .16 * p["glow"] * (1 - luma(lin).clamp(0, 1)))                    # keeps the shadows from going milky
    if p.get("bloom") or p.get("halation"):
        bright = _smooth(luma(lin), .3, .85)
        if p.get("bloom"):
            src = lin * bright
            spill = .5 * _blur(src, r * .7) + .32 * _blur(src, r * 2) + .18 * _blur(src, r * 4.5)
            lin = lin + p["bloom"] * 1.5 * spill * tint
        if p.get("halation"):
            src = _smooth(luma(lin), .45, .95)
            halo = (.6 * _blur(src[None], r * .35) + .4 * _blur(src[None], r))[0] * (1 - .85 * src)
            lin = lin + p["halation"] * .75 * halo * torch.tensor([1., .24, .05], device=x.device)[:, None, None]
    knee = .75                                                                             # roll off instead of clipping
    lin = torch.where(lin > knee, torch.minimum(knee + (1 - knee) * (1 - torch.exp(-(lin - knee).clamp_min(0) / (1 - knee))), lin), lin)
    return torch.maximum(to_srgb(lin), x - .12 * p.get("glow", 0)).clamp(0, 1)


@torch.no_grad()
def develop(x, params):
    """Full render. Radii scale with image size, so preview and export agree."""
    p = internal(params, x.device)
    size = max(x.shape[-2:])
    base = lambda l: _guided(l, size * .015, .01)

    if p.get("denoise"):
        lab = to_oklab(x)
        l = lab[0] + (_guided(lab[0], max(2, size * .0015), .002 * p["denoise"]) - lab[0]) * p["denoise"]
        ab = lab[1:] + (_blur(lab[1:], max(2, size * .003)) - lab[1:]) * p["denoise"] * .8
        x = from_oklab(torch.cat([l[None], ab]))
    if p.get("dehaze"):
        d = p["dehaze"]
        if d > 0:
            haze = _guided(x.min(0).values, size * .02, .003).clamp(0, 1)
            t = 1 - d * .65 * haze
            x = ((x - .95 * (1 - t)) / t).clamp(0, 1)
        else:
            x = x + (.82 - x) * (-d * .45)

    x = tone_color(x, p, base)

    if p.get("clarity") or p.get("texture") or p.get("sharpen"):
        l = luma(x)
        d = 0
        if p.get("clarity"):
            d = d + p["clarity"] * .7 * (l - _guided(l, size * .02, .02)) * (4 * l * (1 - l)).clamp(0, 1)
        if p.get("texture"):
            d = d + p["texture"] * .8 * (l - _blur(l[None], max(1, size * .0025))[0])
        if p.get("sharpen"):
            d = d + p["sharpen"] * 1.2 * (l - _blur(l[None], 1)[0]).clamp(-.12, .12)
        x = (x + d).clamp(0, 1)
    if p.get("glow") or p.get("bloom") or p.get("halation"):
        x = _light(x, p, size)
    h, w = x.shape[-2:]
    if p.get("vignette"):
        yy = torch.linspace(-1, 1, h, device=x.device)[:, None]
        xx = torch.linspace(-1, 1, w, device=x.device)[None]
        m = _smooth(torch.sqrt((xx ** 2 + yy ** 2) / 2), .35, 1.05)
        v = p["vignette"]
        x = x * (1 + v * .8 * m) if v < 0 else x + (1 - x) * v * .8 * m
    if p.get("grain"):
        gen = torch.Generator(device="cpu").manual_seed(7)
        s = 1400 / size * 2 ** (-1.3 * p.get("grain_size", 0))                                  # grain is sized relative to the frame
        n = torch.randn(1, 1, max(2, min(h, round(h * s))), max(2, min(w, round(w * s))), generator=gen).to(x.device)
        n = F.interpolate(n, size=(h, w), mode="bicubic", align_corners=False)[0, 0]
        l = luma(x)
        x = x + n * p["grain"] * .11 * (.35 + 2.6 * l * (1 - l))
    return x.clamp(0, 1)


def to_tensor(rgb, device="cpu"):
    """uint8/uint16 HxWx3 array -> tensor"""
    scale = 65535 if rgb.dtype == np.uint16 else 255
    return torch.from_numpy(rgb.astype(np.float32) / scale).permute(2, 0, 1).contiguous().to(device)


def to_array(x):
    return (x.clamp(0, 1) * 255 + .5).byte().permute(1, 2, 0).cpu().numpy()
