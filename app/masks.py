"""Local adjustments: each mask is a shape plus its own sliders, applied after the global ones.

Coordinates are fractions of the photo, so a mask fits any render size.
"""
import math
import threading
import uuid
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .develop import FINISH, _smooth, clean, develop, luma, to_oklab

KINDS = ("bitmap", "linear", "radial", "luminance", "colour")
LOCAL = {"exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "vibrance", "saturation",
         "texture", "clarity", "dehaze", "sharpen", "denoise"}
SHAPE = {  # name: (default, min, max)
    "linear": {"x0": (.5, -1, 2), "y0": (0, -1, 2), "x1": (.5, -1, 2), "y1": (.5, -1, 2)},
    "radial": {"cx": (.5, -1, 2), "cy": (.5, -1, 2), "rx": (.25, .005, 3), "ry": (.25, .005, 3), "feather": (.5, .01, 1)},
    "luminance": {"lo": (.6, 0, 1), "hi": (1, 0, 1)},
    "colour": {"range": (.4, .02, 1)},
    "bitmap": {},
}
_store: "OrderedDict[str, np.ndarray]" = OrderedDict()      # painted and AI-selected masks
_lock = threading.Lock()


def put(bitmap):
    mid = uuid.uuid4().hex[:12]
    with _lock:
        _store[mid] = bitmap
        while sum(b.nbytes for b in _store.values()) > 600 * 2**20:
            _store.popitem(last=False)
    return mid


def bitmap(mid):
    with _lock:
        if mid in _store:
            _store.move_to_end(mid)
        return _store.get(mid)


def _num(v, default, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return min(max(v, lo), hi) if math.isfinite(v) else default


def tidy(masks):
    """Validated copies of the masks that would change something."""
    out = []
    for m in masks if isinstance(masks, list) else []:
        if not isinstance(m, dict) or m.get("kind") not in KINDS or m.get("off"):
            continue
        params = {k: v for k, v in clean(m.get("params") if isinstance(m.get("params"), dict) else {}).items() if k in LOCAL}
        shape = {k: _num(m.get(k), *spec) for k, spec in SHAPE[m["kind"]].items()}
        item = {"kind": m["kind"], "invert": bool(m.get("invert")), "params": params, **shape}
        if m["kind"] == "bitmap":
            item["bitmap"] = m.get("bitmap") if isinstance(m.get("bitmap"), str) else None
        if m["kind"] == "colour":
            c = m.get("color")
            item["color"] = [_num(v, 0, 0, 1) for v in c[:3]] if isinstance(c, list) and len(c) >= 3 else None
        out.append(item)
    return out[:30]


def linear(x, y, ratio, m):
    """Full at the first point, none at the second, square to the line between them. ratio: width / height."""
    dx, dy = (m["x1"] - m["x0"]) * ratio, m["y1"] - m["y0"]
    return 1 - _smooth(((x - m["x0"]) * ratio * dx + (y - m["y0"]) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)


def radial(x, y, m):
    r = torch.sqrt(((x - m["cx"]) / m["rx"]) ** 2 + ((y - m["cy"]) / m["ry"]) ** 2 + 1e-12)
    return 1 - _smooth(r, 1 - m["feather"], 1)


def portable(masks):
    """The masks a preset can carry to other photos: every kind that is described by rules, not painted by hand.

    A subject mask travels as `auto: "subject"`, and is found again on each photo."""
    out = []
    for m in masks if isinstance(masks, list) else []:
        auto = isinstance(m, dict) and m.get("kind") == "bitmap" and m.get("auto") == "subject"
        t = tidy([m])
        if not t or not t[0]["params"] or (t[0]["kind"] == "bitmap" and not auto) or (t[0]["kind"] == "colour" and not t[0]["color"]):
            continue
        t[0].pop("bitmap", None)
        out.append({**{k: round(v, 4) if isinstance(v, float) else v for k, v in t[0].items()}, "name": str(m.get("name") or m["kind"].title())[:40], **({"auto": "subject"} if auto else {})})
    return out


def resolve(params, subject):
    """Fill in the automatic masks for one photo. `subject` is a stored bitmap id, or None if it could not be found."""
    ms = params.get("masks")
    return params if not ms else {**params, "masks": [{**m, "bitmap": subject} if m.get("auto") == "subject" and not m.get("bitmap") else m for m in ms]}


def coverage(m, base):
    """How strongly the mask covers each pixel, 0..1. `base` is the photo before any adjustment."""
    h, w = base.shape[-2:]
    dev = base.device
    y = (torch.arange(h, device=dev) + .5)[:, None] / h
    x = (torch.arange(w, device=dev) + .5)[None] / w
    kind = m["kind"]
    if kind == "bitmap":
        b = bitmap(m["bitmap"]) if m["bitmap"] else None
        if b is None:
            return torch.zeros(h, w, device=dev)                    # nothing painted yet: no effect, inverted or not
        t = torch.from_numpy(b).to(dev).float()[None, None] / 255
        a = F.interpolate(t, size=(h, w), mode="area" if h < b.shape[0] else "bilinear", **({} if h < b.shape[0] else {"align_corners": False}))[0, 0]
    elif kind == "linear":
        a = linear(x, y, w / h, m)
    elif kind == "radial":
        a = radial(x, y, m)
    elif kind == "luminance":
        l, lo, hi = luma(base), min(m["lo"], m["hi"]), max(m["lo"], m["hi"])
        a = (_smooth(l, lo - .08, lo + .02) if lo > 0 else 1) * (1 - _smooth(l, hi - .02, hi + .08) if hi < 1 else torch.ones_like(l))
    else:
        if not m["color"]:
            return torch.zeros(h, w, device=dev)
        lab, c = to_oklab(base), to_oklab(torch.tensor(m["color"], dtype=torch.float32, device=dev)[:, None, None])
        pure = lambda q: q[1:] / (q[:1] + .08)                      # colour without its shade: dark red stays red, black stays neutral
        strength = float(pure(c).norm())
        by_light = .12 + .6 * math.exp(-(strength / .12) ** 2)      # greys can only be told apart by brightness
        d = (((pure(lab) - pure(c)) ** 2).sum(0) + (by_light * (lab[0] - c[0])) ** 2).sqrt()
        reach = .02 + .28 * m["range"] ** 1.5
        a = 1 - _smooth(d, reach * .6, reach * 1.4)
    a = a.clamp(0, 1)
    return 1 - a if m["invert"] else a


@torch.no_grad()
def render(x, params):
    """Global adjustments, then each mask, then the finishing effects that belong on top."""
    masks = [m for m in tidy((params or {}).get("masks")) if m["params"]]
    p = clean(params)
    if not masks:
        return develop(x, p)
    last = {k: p.pop(k) for k in FINISH if k in p}
    y = develop(x, p)
    for m in masks:
        a = coverage(m, x)
        if a.max() > 0:
            y = y + (develop(y, m["params"]) - y) * a
    return develop(y, last) if last else y


def decode(data):
    m = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None or max(m.shape) > 4096:
        raise ValueError("That mask could not be read.")
    return m
