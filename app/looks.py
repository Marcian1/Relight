"""Look recognition from one photo. (solve.py works out exact settings from a before/after pair.)

estimate   one edited photo -> slider values predicted by a small trained network
rank       one edited photo -> which preset in the library it most likely carries
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .develop import BANDS, _smooth, clean, internal, ok_to_wheel, to_oklab, tone_color

MODEL = Path(__file__).resolve().parent.parent / "models" / "looks" / "looks.pt"
HSL = [f"{k}_{b}" for k in ("hue", "sat", "lum") for b in BANDS]
GRADE = ["sh_a", "sh_b", "hi_a", "hi_b"]
CORE = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "vibrance", "saturation", "fade"] + GRADE
PREDICT = CORE + ["bw"] + [f"sat_{b}" for b in BANDS]


# ------------------------------------------------------------------ helpers
def chart(device="cpu"):
    """A grid of everyday colours. Two looks are alike when they move this grid alike."""
    from .develop import from_oklab
    out = []
    for L in (.08, .2, .35, .5, .65, .8, .93):
        out.append((L, 0, 0))
        for c in (.05, .11):
            if L in (.08, .93) and c > .05:
                continue
            out += [(L, c * math.cos(h), c * math.sin(h)) for h in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    return from_oklab(torch.tensor(out, dtype=torch.float32, device=device).T)


def to_ui(core):
    """Core values -> slider settings."""
    out = {}
    for k, v in core.items():
        v = float(v)
        if k in GRADE:
            continue
        if k == "bw":
            if v > .5:
                out["bw"] = True
        elif k == "exposure":
            out[k] = v if abs(v) > .04 else 0
        else:
            out[k] = round(v * 100) if abs(v) > .025 else 0
    for core_k, ui in (("sh", "shadow"), ("hi", "high")):
        a, b = float(core.get(core_k + "_a", 0)), float(core.get(core_k + "_b", 0))
        s = math.hypot(a, b)
        if s > .04:
            out[f"{ui}_hue"], out[f"{ui}_sat"] = ok_to_wheel(math.degrees(math.atan2(b, a)) % 360), min(100, round(s * 100))
    if out.get("bw"):
        out = {k: v for k, v in out.items() if k.split("_")[0] not in ("sat", "hue", "vibrance", "saturation")}
    return clean(out)


def features(x):
    """Colour and tone statistics. x: (3, B, N) pixels -> (B, F). Independent of pixel order."""
    L, a, b = to_oklab(x)
    c = torch.sqrt(a * a + b * b + 1e-9)
    q = torch.tensor([.005, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .995], device=x.device)
    f = [torch.quantile(L, q, dim=1).T, torch.quantile(c, q[4::2], dim=1).T * 4]
    f += [torch.quantile(x[i], q[[0, 1, 3, 7, 11, 13, 14]], dim=1).T for i in range(3)]
    lo, hi = torch.quantile(L, .01, dim=1, keepdim=True), torch.quantile(L, .99, dim=1, keepdim=True)
    r = ((L - lo) / (hi - lo + 1e-3)).clamp(0, 1)
    neutral = 1 / (1 + (c / .05) ** 2)
    for m in (0, .25, .5, .75, 1):                       # colour cast in each tonal zone
        w = (1 - (r - m).abs() * 4).clamp_min(0) + 1e-4
        wn = w * neutral
        f += [((v * u).sum(1) / u.sum(1))[:, None] * 6 for u in (w, wn) for v in (a, b)]
        f.append(((c * w).sum(1) / w.sum(1))[:, None] * 4)
    hue = torch.atan2(b, a)
    for k in range(8):
        w = ((torch.cos(hue - k * math.pi / 4) - .6) / .4).clamp_min(0) * _smooth(c, .01, .05) + 1e-5
        f += [w.mean(1)[:, None], ((c * w).sum(1) / w.sum(1))[:, None] * 4, ((L * w).sum(1) / w.sum(1))[:, None]]
    f.append(torch.stack([L.std(1), c.std(1) * 4, a.std(1) * 6, b.std(1) * 6], 1))
    return torch.cat(f, 1)


def sample_pixels(rgb, n=4096, seed=0):
    """uint8 HxWx3 -> (3, 1, n), from a softened copy so noise and grain do not matter."""
    import cv2
    s = 256 / max(rgb.shape[:2])
    small = cv2.resize(rgb, (max(8, round(rgb.shape[1] * s)), max(8, round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA)
    flat = small.reshape(-1, 3)
    i = np.random.default_rng(seed).choice(len(flat), n, replace=len(flat) < n)
    return torch.from_numpy(flat[i].astype(np.float32) / 255).T[:, None]


class Net(nn.Module):
    def __init__(self, nf, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(nf) if mean is None else mean)
        self.register_buffer("std", torch.ones(nf) if std is None else std)
        self.body = nn.Sequential(nn.Linear(nf, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, len(PREDICT)))

    def forward(self, f):
        o = self.body(((f - self.mean) / self.std).clamp(-6, 6))
        bw = PREDICT.index("bw")
        return torch.cat([torch.tanh(o[:, :bw]) * 1.2, o[:, bw:bw + 1], torch.tanh(o[:, bw + 1:])], 1)


def as_core(vec, hard=False):
    """(B, P) network output -> dict of (B, 1) core values."""
    d = {k: vec[:, i:i + 1] for i, k in enumerate(PREDICT)}
    d["bw"] = torch.sigmoid(d["bw"])
    if hard:
        d["bw"] = (d["bw"] > .5).float()
    d["fade"] = d["fade"].clamp_min(0)
    return d


# ------------------------------------------------------------------ recogniser
class Recogniser:
    def __init__(self):
        self.net = self.bank = None
        self.cache = {}
        if MODEL.exists():
            d = torch.load(MODEL, map_location="cpu", weights_only=True)
            self.net = Net(d["net"]["mean"].numel())
            self.net.load_state_dict(d["net"])
            self.net.eval()
            self.bank = d["bank"].float() / 255            # (3, images, pixels) unedited sample photos

    @property
    def ready(self):
        return self.net is not None

    @torch.no_grad()
    def estimate(self, rgb):
        f = features(sample_pixels(rgb))
        core = as_core(self.net(f), hard=True)
        return to_ui({k: v.item() for k, v in core.items()})

    @torch.no_grad()
    def _cloud(self, params):
        """What this preset does to the statistics of ordinary photos."""
        key = repr(sorted(params.items()))
        if key not in self.cache:
            self.cache[key] = features(tone_color(self.bank, internal(params)))
        return self.cache[key]

    @torch.no_grad()
    def rank(self, rgb, presets):
        """Posterior probability for each preset, including 'no look'."""
        clouds = [self._cloud({})] + [self._cloud(p["params"]) for p in presets]
        probs = posterior(clouds, features(sample_pixels(rgb)))[0]
        order = probs.argsort(descending=True).tolist()
        return [{"id": presets[i - 1]["id"] if i else None, "name": presets[i - 1]["name"] if i else "No preset", "score": round(probs[i].item(), 4)} for i in order]


def posterior(clouds, f, shrink=.08):
    """Linear discriminant analysis, so newly added presets work with no retraining."""
    mu = torch.stack([c.mean(0) for c in clouds]).double()
    r = torch.cat([c.double() - m for c, m in zip(clouds, mu)])
    sd = r.std(0) + 1e-3
    r = r / sd
    cov = r.T @ r / len(r)
    cov = (1 - shrink) * cov + shrink * torch.eye(cov.shape[0], dtype=torch.float64, device=cov.device)
    chol = torch.linalg.cholesky(cov)
    white = lambda v: torch.linalg.solve_triangular(chol, (v / sd).T, upper=False).T
    d = -.25 * torch.cdist(white(f.double()), white(mu)) ** 2      # tempered: photos vary more than the sample set
    d[:, 0] += math.log(3)                               # the first class is "no preset", the most common case
    return torch.softmax(d, 1)


@torch.no_grad()
def similar(params, presets, n=5):
    """Compare known settings with the library by what they do to a colour chart."""
    c = chart()
    effect = lambda p: to_oklab(tone_color(c, internal(p)))
    me, zero = effect(params), effect({})
    out = []
    for p in presets:
        e = effect(p["params"])
        d = (e - me).pow(2).sum(0).sqrt().mean()
        scale = torch.maximum((me - zero).pow(2).sum(0).sqrt().mean(), (e - zero).pow(2).sum(0).sqrt().mean()) + .01
        out.append({"id": p["id"], "name": p["name"], "score": round(max(0.0, 1 - float(d / scale)), 4)})
    return sorted(out, key=lambda m: -m["score"])[:n]
