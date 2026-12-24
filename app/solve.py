"""Work out a whole look from an original and its edited version: sliders, RGB curves and masks.

1. Fit the settings that apply to the whole photo.
2. See where they fall short, and pick the mask shapes that explain the rest.
3. Fit everything together, letting gradients move, then drop masks that do not earn their place.
Every step runs on the real develop engine, so the answer is a set of slider values this editor can apply.
"""
import math

import cv2
import numpy as np
import torch

from . import masks
from .develop import _smooth, clean, ok_to_wheel, to_oklab, tone_color
from .looks import CORE, HSL, to_ui

LOCALS = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "vibrance", "saturation"]
KNOTS = (0, 48, 104, 168, 255)
CHANNELS = ("curve", "curve_r", "curve_g", "curve_b")
WEIGHT = torch.tensor([1.0, 2.0, 2.0])[:, None]
SIDE = 256


def _basis():
    """256 x knots matrix: smooth curve through the knots, the same one develop.curve_lut draws."""
    x = np.array(KNOTS, float)
    out = np.zeros((256, len(x)))
    for k in range(len(x)):
        y = np.eye(len(x))[k]
        d = np.diff(y) / np.diff(x)
        m = np.concatenate([[d[0]], (d[1:] + d[:-1]) / 2, [d[-1]]])
        g = np.arange(256.0)
        i = np.clip(np.searchsorted(x, g, side="right") - 1, 0, len(d) - 1)
        h = x[i + 1] - x[i]
        t = (g - x[i]) / h
        out[:, k] = (2*t**3 - 3*t**2 + 1) * y[i] + (t**3 - 2*t**2 + t) * h * m[i] + (-2*t**3 + 3*t**2) * y[i+1] + (t**3 - t**2) * h * m[i+1]
    return torch.tensor(out, dtype=torch.float32)


BASIS, IDENTITY = _basis(), torch.arange(256.) / 255


class Fit:
    def __init__(self, x, goal, xx, yy, ratio, mono, subject=None):
        self.x, self.goal, self.xx, self.yy, self.ratio, self.mono, self.subject = x, goal, xx, yy, ratio, mono, subject
        self.names = CORE + ["mid_a", "mid_b", "vignette"] + ([k for k in HSL if k.startswith("lum")] if mono else HSL)
        self.g = torch.zeros(len(self.names))
        self.curves = torch.zeros(4, len(KNOTS))                 # offsets from a straight line, in tenths
        self.masks = []                                          # dicts: kind, shape tensor, params tensor
        self.reg = torch.tensor([.0004 if k in CORE and k not in ("sh_a", "sh_b", "hi_a", "hi_b") else .0005 if k in HSL else .0012 for k in self.names])
        self.edge = _smooth(torch.sqrt(((xx * 2 - 1) ** 2 + (yy * 2 - 1) ** 2) / 2), .35, 1.05)

    def shape(self, m):
        if m["kind"] == "subject":
            return self.subject
        s = m["shape"]
        if m["kind"] == "linear":
            return masks.linear(self.xx, self.yy, self.ratio, dict(x0=s[0], y0=s[1], x1=s[2], y1=s[3]))
        return masks.radial(self.xx, self.yy, dict(cx=s[0], cy=s[1], rx=s[2].clamp_min(.06), ry=s[3].clamp_min(.06), feather=.9))

    def render(self, g, curves, ms, skip=None):
        p = {k: g[i] if k == "exposure" else g[i].clamp(-1, 1) for i, k in enumerate(self.names)}
        vig = p.pop("vignette")
        p["fade"] = p["fade"].clamp_min(0)
        if self.mono:
            p["bw"] = 1.0
        for i, k in enumerate(CHANNELS):
            if not (self.mono and i) and (curves.requires_grad or curves[i].abs().max() > 0):
                p[k] = (IDENTITY + BASIS @ (curves[i] * .1)).clamp(0, 1)
        y = tone_color(self.x, p)
        for j, m in enumerate(ms):
            if j != skip:
                q = {k: m["params"][i] if k == "exposure" else m["params"][i].clamp(-1, 1) for i, k in enumerate(LOCALS) if not (self.mono and k in ("temp", "tint", "vibrance", "saturation"))}
                y = y + (tone_color(y, q) - y) * self.shape(m)
        return torch.where(vig < 0, y * (1 + vig * .8 * self.edge), y + (1 - y) * vig * .8 * self.edge)

    def miss(self, y):
        return ((to_oklab(y) - self.goal).abs()[:, 0] * WEIGHT).sum(0)

    @torch.no_grad()
    def error(self, skip=None):
        return float(self.miss(self.render(self.g, self.curves, self.masks, skip)).mean())

    def run(self, steps, lr=.05):
        g, c = self.g.clone().requires_grad_(), self.curves.clone().requires_grad_()
        ms = [{**m, "params": m["params"].clone().requires_grad_(), **({"shape": m["shape"].clone().requires_grad_()} if m["kind"] != "subject" else {})} for m in self.masks]
        groups = [{"params": [g, c] + [m["params"] for m in ms], "lr": lr}]
        if any("shape" in m for m in ms):
            groups.append({"params": [m["shape"] for m in ms if "shape" in m], "lr": lr * .25})
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.002)
        for _ in range(steps):
            opt.zero_grad()
            loss = self.miss(self.render(g, c, ms)).mean() / 3 + (g.abs() * self.reg).sum() + c.abs().sum() * .0005 + sum(m["params"].abs().sum() for m in ms) * .0005
            loss.backward()
            opt.step()
            sched.step()
        self.g, self.curves = g.detach(), c.detach()
        self.masks = [{k: v.detach() if torch.is_tensor(v) else v for k, v in m.items()} for m in ms]

    # ------------------------------------------------------------ choosing masks
    def candidates(self):
        if self.subject is not None:
            yield {"kind": "subject"}, self.subject
        for deg in range(0, 360, 30):
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            for start, end in ((-.5, 0), (-.45, .35), (-.2, .15)):
                m = {"kind": "linear", "shape": torch.tensor([.5 + start * c, .5 + start * s, .5 + end * c, .5 + end * s])}
                yield m, self.shape(m)
        for cx in (.2, .5, .8):
            for cy in (.2, .5, .8):
                for r in (.3, .55):
                    m = {"kind": "radial", "shape": torch.tensor([cx, cy, r, r * min(self.ratio, 1.6)])}
                    yield m, self.shape(m)

    @torch.no_grad()
    def choose(self, limit):
        """Greedy: which shapes best explain what the settings so far got wrong?"""
        now = to_oklab(self.render(self.g, self.curves, self.masks))[:, 0]
        left = ((self.goal[:, 0] - now) * WEIGHT).T.clamp(-.25, .25)                 # clamped, so text or logos on a photo do not steer it
        level = now[0]
        tone = torch.stack([torch.ones_like(level), level - .5, (level - .5) ** 2], 1)
        start, picked, used = float(left.pow(2).sum()), [], []
        shapes = list(self.candidates())
        for _ in range(limit):
            best = None
            for m, a in shapes:
                if a.mean() < .02 or a.mean() > .97 or any(m is u for u in used) or (m["kind"] == "subject" and any(o["kind"] == "subject" for o in self.masks)):
                    continue
                A = tone * a[0, :, None]
                sol = torch.linalg.solve(A.T @ A + torch.eye(3) * .05, A.T @ left)
                rest = left - A @ sol
                gain = (float(left.pow(2).sum()) - float(rest.pow(2).sum())) / max(start, 1e-9) * (1.15 if m["kind"] == "subject" else 1)
                if best is None or gain > best[0]:
                    best = (gain, m, rest)
            if not best or best[0] < .05:
                break
            used.append(best[1])
            left = best[2]
            picked.append({**best[1], "params": torch.zeros(len(LOCALS))})
        return picked


def _name(m):
    if m["kind"] == "subject":
        return "Subject"
    dx, dy = (m["shape"][0] - m["shape"][2], m["shape"][1] - m["shape"][3]) if m["kind"] == "linear" else (m["shape"][0] - .5, m["shape"][1] - .5)
    side = " ".join(w for w in ("top" if dy < -.12 else "bottom" if dy > .12 else "", "left" if dx < -.12 else "right" if dx > .12 else "") if w) or "centre"
    lift = float(m["params"][0])
    return f"{'Light' if lift > .08 else 'Shade' if lift < -.08 else 'Colour'}, {side}"


def _small(im, w, h):
    return torch.from_numpy(cv2.GaussianBlur(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32) / 255).permute(2, 0, 1)


def fit_look(before, after, subject=None, local=True):
    """uint8 photos of the same shot -> {params, error, unedited, whole}. `subject` is an optional 0..1 map of the main subject.

    error: average colour difference left, unedited: with no settings, whole: with the overall settings but no masks."""
    ra, rb = before.shape[1] / before.shape[0], after.shape[1] / after.shape[0]
    if abs(ra / rb - 1) > .03:
        raise ValueError("The before and after photos are framed differently. Use the same shot, uncropped.")
    w, h = (SIDE, max(8, round(SIDE / ra))) if ra >= 1 else (max(8, round(SIDE * ra)), SIDE)
    x, y = _small(before, w, h), _small(after, w, h)
    goal = to_oklab(y)
    mono = bool(torch.sqrt(goal[1] ** 2 + goal[2] ** 2).std() < .012 and torch.sqrt((to_oklab(x)[1:] ** 2).sum(0)).mean() > .02)
    pick = torch.from_numpy(np.random.default_rng(0).permutation(h * w)[:9000])
    take = lambda t: t.reshape(-1, h * w)[:, pick][:, None]
    yy, xx = torch.meshgrid((torch.arange(h) + .5) / h, (torch.arange(w) + .5) / w, indexing="ij")
    who = None if subject is None else torch.from_numpy(cv2.resize(subject.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA))
    fit = Fit(take(x), take(goal), take(xx)[0], take(yy)[0], w / h, mono, None if who is None else take(who)[0])
    fit.run(110)
    whole = fit.error()
    if local and whole > .012:
        alone = (fit.g, fit.curves)
        for steps in (110, 110):                                  # the big changes first, then what they were hiding
            more = fit.choose(2)
            if not more:
                break
            fit.masks = fit.masks + more
            fit.run(steps, .04)
        if fit.masks:
            while fit.masks:                                      # keep only masks that clearly help
                now = fit.error()
                cost = [fit.error(skip=i) - now for i in range(len(fit.masks))]
                i = int(np.argmin(cost))
                if cost[i] > .04 * whole:
                    break
                fit.masks.pop(i)
                fit.run(40, .02)
            if not fit.masks or fit.error() > .9 * whole:
                fit.masks, (fit.g, fit.curves) = [], alone
    params = _export(fit)
    from .develop import to_oklab as lab
    shown = params
    if who is not None and any(m.get("auto") for m in params.get("masks", [])):
        shown = masks.resolve(params, masks.put((who.numpy() * 255).astype(np.uint8)))
    off = lambda im: float((lab(im) - goal).pow(2).sum(0).sqrt().mean())
    return {"params": params, "error": off(masks.render(x, shown)), "unedited": off(x), "whole": whole}


def _export(fit):
    core = {k: fit.g[i].item() for i, k in enumerate(fit.names)}
    core = {k: v if k == "exposure" else max(-1, min(1, v)) for k, v in core.items()}
    if fit.mono:
        core["bw"] = 1.0
    params = to_ui({k: v for k, v in core.items() if not k.startswith("mid_")})
    mid = math.hypot(core["mid_a"], core["mid_b"])
    if mid > .04:
        params["mid_hue"], params["mid_sat"] = ok_to_wheel(math.degrees(math.atan2(core["mid_b"], core["mid_a"])) % 360), min(100, round(mid * 100))
    for i, k in enumerate(CHANNELS):
        lift = fit.curves[i] * .1 * 255
        if not (fit.mono and i) and lift.abs().max() > 2.5:
            ys = np.maximum.accumulate([min(255, max(0, round(a + float(b)))) for a, b in zip(KNOTS, lift)])
            params[k] = [[a, int(b)] for a, b in zip(KNOTS, ys)]
    out = clean(params)
    ms = []
    for m in fit.masks:
        p = to_ui({k: m["params"][i].item() if k == "exposure" else max(-1, min(1, m["params"][i].item())) for i, k in enumerate(LOCALS) if not (fit.mono and k in ("temp", "tint", "vibrance", "saturation"))})
        s = [round(float(v), 4) for v in m.get("shape", [])]
        item = {"name": _name(m), "params": p}
        if m["kind"] == "subject":
            item.update(kind="bitmap", auto="subject")
        elif m["kind"] == "linear":
            item.update(kind="linear", x0=s[0], y0=s[1], x1=s[2], y1=s[3])
        else:
            item.update(kind="radial", cx=s[0], cy=s[1], rx=max(.06, s[2]), ry=max(.06, s[3]), feather=.9)
        ms.append(item)
    ms = masks.portable(ms)
    return {**out, **({"masks": ms} if ms else {})}
