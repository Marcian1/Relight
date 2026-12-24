"""Local AI: click-to-select (SAM 2.1) and generative fill (FLUX.2 klein 4B, 4-bit)."""
import gc
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

MODELS = Path(__file__).resolve().parent.parent / "models"


def _device():
    """The NVIDIA card, if there is one this PyTorch can really use. Cards before the GTX 16 series are too old."""
    try:
        if torch.cuda.is_available() and (torch.ones(2, device="cuda") + 1).sum().item() == 4:
            return "cuda"
    except Exception:
        pass
    return "cpu"


DEVICE = _device()
STEPS = 4
AREA = 768 * 768          # working size of one edit; larger is sharper but slower

STYLES = ["in warm terracotta and natural materials", "in deep navy blue with a modern shape", "in light natural wood and cream linen tones",
          "in charcoal grey with brass details", "in soft sage green with a classic shape", "in mustard yellow with a retro shape"]


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self):
        self.sam = self.pipe = self.fill = None
        self.state = {"select": "waiting", "generate": "waiting"}
        self.gpu = threading.Lock()          # one model pass at a time
        self.embeds, self.sam_cache = {}, {}

    # -------------------------------------------------------------- loading
    def load(self):
        for key, fn in (("select", self._load_sam), ("generate", self._load_flux)):
            if self.state[key] == "ready":
                continue
            self.state[key] = "loading"
            try:
                fn()
                self.state[key] = "ready"
            except Exception as e:                       # the editor stays usable without AI
                self.state[key] = f"error: {type(e).__name__}: {e}"[:300]

    def _load_sam(self):
        from transformers import Sam2Model, Sam2Processor
        self.sam_proc = Sam2Processor.from_pretrained(MODELS / "sam2")
        self.sam = Sam2Model.from_pretrained(MODELS / "sam2", dtype=torch.float32).to(DEVICE).eval()

    def _load_flux(self):
        if DEVICE != "cuda":
            raise RuntimeError("It needs an NVIDIA RTX card with an up-to-date driver (580 or newer).")
        from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinInpaintPipeline, Flux2KleinPipeline,
                               Flux2Transformer2DModel, GGUFQuantizationConfig)
        from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM
        base = MODELS / "flux-base"
        cfg = AutoConfig.from_pretrained(MODELS / "text-encoder")
        cfg.num_hidden_layers = 28                       # the image model only reads layers up to 27
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = cfg.layer_types[:28]
        te = Qwen3ForCausalLM.from_pretrained(MODELS / "text-encoder", config=cfg, dtype=torch.bfloat16, device_map={"": 0}).eval()
        te.lm_head = torch.nn.Identity()
        te.to("cpu")
        torch.cuda.empty_cache()
        tr = Flux2Transformer2DModel.from_single_file(
            str(MODELS / "flux-gguf" / "flux-2-klein-4b-Q4_K_M.gguf"), config=str(base), subfolder="transformer",
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16).to(DEVICE)
        parts = dict(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(base / "scheduler"),
                     vae=AutoencoderKLFlux2.from_pretrained(base / "vae", torch_dtype=torch.bfloat16).to(DEVICE),
                     text_encoder=te, tokenizer=AutoTokenizer.from_pretrained(base / "tokenizer"), transformer=tr, is_distilled=True)
        self.pipe, self.fill = Flux2KleinPipeline(**parts), Flux2KleinInpaintPipeline(**parts)
        for p in (self.pipe, self.fill):
            p.set_progress_bar_config(disable=True)
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ selection
    @torch.inference_mode()
    def segment(self, key, rgb, points=None, labels=None, box=None, level=None):
        """rgb: uint8 proxy. points in pixels, label 1 adds, 0 removes.

        A click fits a part, a whole, or something in between; `level` 0..2 picks by size.
        Returns (float mask 0..1, level used)."""
        with self.gpu:
            if key not in self.sam_cache:
                inp = self.sam_proc(images=Image.fromarray(rgb), return_tensors="pt").to(DEVICE)
                while len(self.sam_cache) >= 3:
                    self.sam_cache.pop(next(iter(self.sam_cache)))
                self.sam_cache[key] = self.sam.get_image_embeddings(inp["pixel_values"])
            h, w = rgb.shape[:2]
            size = torch.tensor([[h, w]])
            kw = {}
            if points:
                kw.update(input_points=[[points]], input_labels=[[labels or [1] * len(points)]])
            if box:
                kw["input_boxes"] = [[box]]
            inp = self.sam_proc(original_sizes=size, return_tensors="pt", **kw).to(DEVICE)
            single = bool(box) or len(points or []) > 1
            out = self.sam(image_embeddings=self.sam_cache[key], multimask_output=not single,
                           **{k: v for k, v in inp.items() if k in ("input_points", "input_labels", "input_boxes")})
            logits, iou = out.pred_masks[0, 0].float(), out.iou_scores[0, 0].float()
            best = 0
            if not single:
                order = (logits > 0).flatten(1).sum(1).argsort()
                if level is None:
                    level = int((iou[order] + torch.tensor([0, .1, .2], device=iou.device)).argmax())
                level = min(max(level, 0), 2)
                best = int(order[level])
            m = torch.nn.functional.interpolate(logits[best][None, None], size=(h, w), mode="bicubic", align_corners=False)[0, 0]
            return torch.sigmoid(m * 1.5).cpu().numpy(), level or 0

    @torch.inference_mode()
    def subject(self, key, rgb):
        """Find the main subject: try a grid of clicks and keep the best whole, clearly outlined, central shape."""
        self.segment(key, rgb, [[rgb.shape[1] / 2, rgb.shape[0] / 2]])                  # makes sure the photo is encoded
        h, w = rgb.shape[:2]
        with self.gpu:
            grid = [[[x * w, y * h]] for y in (.2, .32, .44, .56, .68, .8) for x in (.2, .32, .44, .56, .68, .8)]
            inp = self.sam_proc(original_sizes=torch.tensor([[h, w]]), input_points=[grid], input_labels=[[[1]] * len(grid)], return_tensors="pt").to(DEVICE)
            out = self.sam(image_embeddings=self.sam_cache[key], multimask_output=True, **{k: v for k, v in inp.items() if k in ("input_points", "input_labels")})
            logits, iou = out.pred_masks[0].flatten(0, 1).float(), out.iou_scores[0].flatten().float()
            on = (logits > 0).float()
            n = logits.shape[-1]
            area = on.mean((1, 2))
            total = on.sum((1, 2)).clamp_min(1)
            axis = (torch.arange(n, device=on.device) + .5) / n
            off = torch.hypot((on.sum(1) @ axis) / total - .5, ((on.sum(2) @ axis) / total - .52) * .8)
            firm = (logits > 1).float().sum((1, 2)) / (logits > -1).float().sum((1, 2)).clamp_min(1)       # a crisp outline
            touch = torch.stack([on[:, 0].mean(1), on[:, :, 0].mean(1), on[:, :, -1].mean(1), .4 * on[:, -1].mean(1)]).sum(0)   # scenery runs off the edges
            votes = torch.stack([on[:, int(p[0][1] / h * n), int(p[0][0] / w * n)] for p in grid]).mean(0)
            lab = cv2.cvtColor(cv2.GaussianBlur(fit8(rgb, n, n), (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32) * (.5, 1.6, 1.6)
            lab = torch.from_numpy(lab.astype(np.float32)).to(on.device).reshape(-1, 3)
            mean = lambda k: (k.flatten(1) @ lab) / k.sum((1, 2)).clamp_min(1)[:, None]
            ring = (torch.nn.functional.max_pool2d(on[:, None], 31, 1, 15)[:, 0] - on).clamp_min(0)
            inside = mean(on)
            pops = (torch.minimum((inside - mean(ring)).norm(dim=1), (inside - lab.mean(0)).norm(dim=1)) / 60).clamp(max=1)       # differs from its surroundings and from the photo as a whole
            # Weights were fitted to the sample photos: whole, crisp, colourful shapes that stay off the edges win.
            score = (iou + 1.41 * firm + 1.85 * area.clamp(max=.55).sqrt() + 1.95 * pops + 1.41 * votes - .36 * off - 3.27 * touch
                     - 3 * (area - .6).clamp_min(0) - 200 * (.004 - area).clamp_min(0))
            best = score.argmax()
            # A hat can outshine the person holding it, so near ties go to the larger shape,
            # unless it wraps around the smaller one: that is the wall or floor behind it.
            around = (torch.nn.functional.max_pool2d(on[best][None, None], 13, 1, 6)[0, 0] - on[best]).clamp_min(0)
            wraps = (on * around).sum((1, 2)) / around.sum().clamp_min(1) > .44
            near = (score > score[best] - .3) & ~wraps & (touch < .35) & (area < .6) & (iou > .8)
            near[best] = True
            best = torch.where(near, area, 0.).argmax()
            m = torch.nn.functional.interpolate(logits[best][None, None], size=(h, w), mode="bicubic", align_corners=False)[0, 0]
            return torch.sigmoid(m * 1.5).cpu().numpy()

    # ----------------------------------------------------------- generation
    @torch.inference_mode()
    def prepare(self, prompts):
        """Encode prompts. The text reader lives in RAM; an 8 GB card needs the room for images."""
        todo = [p for p in dict.fromkeys(prompts) if p not in self.embeds]
        if todo:
            te = self.pipe.text_encoder
            try:
                te.to(DEVICE)
                for p in todo:
                    self.embeds[p] = self.pipe.encode_prompt(prompt=p, device=DEVICE)[0].cpu()
            finally:
                te.to("cpu")
                torch.cuda.empty_cache()
        while len(self.embeds) > 100:
            self.embeds.pop(next(iter(self.embeds)))

    def _run(self, pipe, prompt, seed, tick=None, **kw):
        def step(_p, i, _t, k):
            if tick:
                tick((i + 1) / STEPS)
            if i == STEPS - 1:
                torch.cuda.empty_cache()                 # hand the denoiser's scratch memory to the decoder
            return k
        with self.gpu, torch.inference_mode():
            self.prepare([prompt])
            embeds = self.embeds[prompt].to(DEVICE)
            try:
                return pipe(prompt_embeds=embeds, num_inference_steps=STEPS, guidance_scale=1.0,
                            generator=torch.Generator("cpu").manual_seed(seed), callback_on_step_end=step, **kw).images[0]
            finally:
                torch.cuda.empty_cache()

    def imagine(self, prompt, w=1024, h=1024, seed=0, image=None, tick=None):
        return self._run(self.pipe, prompt, seed, tick, width=w, height=h, **({"image": image} if image is not None else {}))

    # -------------------------------------------------------------- editing
    def edit(self, kind, rgb, mask, prompt="", seed=0, tick=None):
        """rgb: full-size uint8/uint16. mask: any size, white = area to change. Returns the full-size result.

        Only masked pixels change; everything else is copied from the original."""
        H, W = rgb.shape[:2]
        m = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        if kind == "background":
            return self._background(rgb, m, prompt, seed, tick)
        hole = tidy(m)
        ys, xs = np.where(hole)
        if not len(ys):
            raise ValueError("Select something in the photo first.")
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        near = max(3, round(max(W, H) * .004))
        size = min(bw, bh)
        if kind == "remove":                             # reach past the outline to catch soft edges
            hole = blur = grown(attached(rgb, hole), near + round(.05 * size))
        else:
            # The new object fills the blurred part; the wider hole leaves room for its shadow and outline.
            blur = grown(roomy(hole), round(.03 * size) + near) if prompt else grown(hole, near)
            hole = grown(roomy(hole), round(.14 * size) + near)
        box = window(hole, W, H)
        x0, y0, x1, y1 = box
        w, h = work_size(x1 - x0, y1 - y0)
        crop = fit8(rgb[y0:y1, x0:x1], w, h)
        cut = lambda a: cv2.resize(a[y0:y1, x0:x1].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > .4
        ch = cut(hole)
        # The model edits what it is shown, so the old object is blurred away first and the prompt says what the blur is.
        source, extra = prefill(crop, cut(blur)), {}
        if kind == "remove":
            text = ("Repair the blurred area: restore sharp, detailed background that continues the surrounding surfaces, textures, lines and light. "
                    + (f"Only {prompt} is visible there. " if prompt else "") + "The place is empty there. No new object is added.")
        else:
            if prompt:
                what = prompt
            else:                                        # show the old object separately and ask for an alternative to it
                what = ("an alternative to the object shown in the second image: the same kind of object and the same size, but a clearly different design "
                        f"{STYLES[seed % len(STYLES)]}")
                extra["image_reference"] = Image.fromarray(portrait(rgb, m))
            text = (f"Replace the blurred area with {what}. It rests naturally in the scene, with matching perspective, scale, light direction, focus and a realistic contact shadow. "
                    "Around it, the background is sharp and continues seamlessly. Realistic photograph.")
        out = self._run(self.fill, text, seed, tick, image=Image.fromarray(source), mask_image=Image.fromarray((ch * 255).astype(np.uint8)), strength=1.0, **extra)
        return blend(rgb, np.asarray(out.convert("RGB")), hole, box, near)

    def _background(self, rgb, m, prompt, seed, tick):
        H, W = rgb.shape[:2]
        keep = refine(rgb, 1 - m)
        if keep.max() < .5:
            raise ValueError("Select what to keep first.")
        w, h = work_size(W, H)
        small = fit8(rgb, w, h)
        a = cv2.resize(keep, (w, h), interpolation=cv2.INTER_AREA)
        source = (small * a[..., None] + 128 * (1 - a[..., None])).astype(np.uint8)
        text = (f"Replace the plain grey background with {prompt or 'a simple, softly lit setting that suits the subject'}. The subject stays exactly the same and stands naturally in the new place, "
                "with matching perspective, light direction and depth of field. No grey backdrop remains. Realistic photograph.")
        out = self._run(self.fill, text, seed, tick, image=Image.fromarray(source), mask_image=Image.fromarray(((a < .5) * 255).astype(np.uint8)), strength=1.0)
        back = cv2.resize(np.asarray(out.convert("RGB")), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        top = 65535 if rgb.dtype == np.uint16 else 255
        fore = clean_edges(rgb.astype(np.float32) / top, keep)
        a = keep[..., None]
        return ((fore * a + back * (1 - a)).clip(0, 1) * top + .5).astype(rgb.dtype)


# -------------------------------------------------------------------- masks
def _disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def grown(mask, r):
    """Dilate; large radii run at reduced size, which is much faster."""
    r = max(1, int(r))
    s = max(1, r // 12)
    H, W = mask.shape
    small = cv2.resize(mask.astype(np.uint8), (max(1, W // s), max(1, H // s)), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_NEAREST)
    big = cv2.dilate((small > 0).astype(np.uint8), _disc(max(1, round(r / s))))
    return (cv2.resize(big, (W, H), interpolation=cv2.INTER_NEAREST) > 0) | mask


def tidy(m):
    """Drop specks and fill pinholes."""
    b = (m > .5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    if n > 2:
        big = st[1:, cv2.CC_STAT_AREA].max()
        b = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > big * .002]).astype(np.uint8)
    cs, _ = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    total = b.sum()
    for c in cs:
        if cv2.contourArea(c) < total * .02:
            cv2.drawContours(b, [c], -1, 1, -1)
    return b > 0


def attached(rgb, obj):
    """Shadow and reflection touching the object: nearby areas that stand out from what the surroundings predict.

    Works small and smoothed, so texture is ignored and only broad dark or coloured patches count."""
    H, W = obj.shape
    s = 480 / max(H, W)
    w, h = max(8, round(W * s)), max(8, round(H * s))
    small = cv2.resize(obj.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .3
    if not small.any():
        return obj
    ys, xs = np.where(small)
    size = max(np.ptp(ys), np.ptp(xs)) + 1
    img = fit8(rgb, w, h)
    near = grown(small, max(4, .8 * size))                          # shadows start here at most
    if near.mean() > .6:
        return obj
    lab = lambda a: cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), max(1.2, size * .02))
    skirt = grown(small, 2)
    seen, expect = lab(prefill(img, skirt)), lab(prefill(img, near))
    ring = near & ~skirt
    d = seen - expect
    diff = np.sqrt((np.minimum(d[..., 0], 0) * .9) ** 2 + (d[..., 1] * 1.6) ** 2 + (d[..., 2] * 1.6) ** 2)      # darker, or tinted
    noise = np.median(diff[ring]) if ring.any() else 0
    odd = (ring & (diff > max(16, 2.2 * noise))) | skirt
    n, lab_ = cv2.connectedComponents(odd.astype(np.uint8))
    keep = np.isin(lab_, np.unique(lab_[small])) & odd
    if keep.sum() > small.sum() * 2.5 + 40:                          # that is scenery, not a shadow
        return obj
    keep = cv2.dilate(keep.astype(np.float32), _disc(max(2, round(size * .03))))
    return (cv2.resize(keep, (W, H), interpolation=cv2.INTER_LINEAR) > .5) | obj


def roomy(hole):
    """Convex outline per object, so a new object is not forced into the old silhouette."""
    out = np.zeros(hole.shape, np.uint8)
    for c in cv2.findContours(hole.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        cv2.fillConvexPoly(out, cv2.convexHull(c), 1)
    return out > 0


def portrait(rgb, m, size=400):
    """The selected object on its own, on plain grey, as a small reference picture."""
    ys, xs = np.where(m > .5)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = size / max(y1 - y0, x1 - x0)
    w, h = max(64, round((x1 - x0) * s)), max(64, round((y1 - y0) * s))
    a = cv2.resize(m[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return (fit8(rgb[y0:y1, x0:x1], w, h) * a + 128 * (1 - a)).astype(np.uint8)


def window(hole, W, H):
    """Area handed to the model: the hole plus enough surroundings to read the scene."""
    ys, xs = np.where(hole)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0)
    want = max(side * 2.2, min(768, max(W, H)))
    def span(a, b, full):
        size = min(full, max(want, (b - a) * 1.5))
        s = min(max((a + b) / 2 - size / 2, 0), full - size)
        return int(round(s)), int(round(s + size))
    (x0, x1), (y0, y1) = span(x0, x1, W), span(y0, y1, H)
    return x0, y0, x1, y1


def work_size(w, h):
    s = min(math.sqrt(AREA / (w * h)), max(1.0, 576 / max(w, h)))      # small crops are enlarged only a little
    return max(256, int(w * s) // 16 * 16), max(256, int(h * s) // 16 * 16)


def fit8(rgb, w, h):
    if rgb.dtype == np.uint16:
        rgb = (rgb >> 8).astype(np.uint8)
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if w < rgb.shape[1] else cv2.INTER_CUBIC)


def prefill(rgb, hole):
    """Smoothly spread the surrounding colours over the hole, so the model never sees the old object."""
    img, wt = rgb.astype(np.float32) * ~hole[..., None], (~hole).astype(np.float32)
    levels = []
    while min(wt.shape) > 2:
        levels.append((img, wt))
        size = (max(1, wt.shape[1] // 2), max(1, wt.shape[0] // 2))
        img, wt = cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.resize(wt, size, interpolation=cv2.INTER_AREA)
    out = img / np.maximum(wt, 1e-4)[..., None]
    for img, wt in reversed(levels):
        up = cv2.resize(out, (wt.shape[1], wt.shape[0]), interpolation=cv2.INTER_LINEAR)
        k = np.clip(wt, 0, 1)[..., None]
        out = img + up * (1 - k)
    return np.where(hole[..., None], out, rgb).clip(0, 255).astype(np.uint8)


def blend(rgb, gen, hole, box, feather):
    """Colour-match the generated patch to its surroundings and feather it in."""
    x0, y0, x1, y1 = box
    top = 65535 if rgb.dtype == np.uint16 else 255
    orig = rgb[y0:y1, x0:x1].astype(np.float32) / top
    h, w = orig.shape[:2]
    g = cv2.resize(gen, (w, h), interpolation=cv2.INTER_CUBIC if w > gen.shape[1] else cv2.INTER_AREA).astype(np.float32) / 255
    hh = hole[y0:y1, x0:x1]
    sw, sh = max(8, w // 8), max(8, h // 8)                  # colour drift is smooth, so measure it small
    known = cv2.resize((~hh).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    diff = cv2.resize((orig - g) * ~hh[..., None], (sw, sh), interpolation=cv2.INTER_AREA)
    s = max(sw, sh) * .05
    drift = cv2.GaussianBlur(diff, (0, 0), s) / (cv2.GaussianBlur(known, (0, 0), s)[..., None] + .02)
    g = g + cv2.resize(drift, (w, h), interpolation=cv2.INTER_LINEAR).clip(-.12, .12)
    a = cv2.GaussianBlur(hh.astype(np.float32), (0, 0), max(1.0, feather * .5))
    a = ((a - .5) * 2).clip(0, 1)                            # feather inward only: pixels outside the hole stay untouched
    a = a[..., None]
    out = rgb.copy()
    out[y0:y1, x0:x1] = ((orig * (1 - a) + g * a).clip(0, 1) * top + .5).astype(rgb.dtype)
    return out


def refine(rgb, keep):
    """Snap a soft cutout to real image edges (guided filter on the photo itself)."""
    H, W = keep.shape
    s = min(1.0, 2000 / max(H, W))
    size = (max(1, round(W * s)), max(1, round(H * s)))
    guide = cv2.cvtColor(fit8(rgb, *size), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    p = cv2.resize(keep, size, interpolation=cv2.INTER_AREA)
    r = max(2, round(max(size) * .004))
    box = lambda v: cv2.blur(v, (2 * r + 1, 2 * r + 1))
    mi, mp = box(guide), box(p)
    a = (box(guide * p) - mi * mp) / (box(guide * guide) - mi * mi + 1e-4)
    b = mp - a * mi
    q = box(a) * guide + box(b)
    sure = cv2.erode((p > .5).astype(np.uint8), _disc(r * 2)), cv2.dilate((p > .5).astype(np.uint8), _disc(r * 2))
    q = np.where(sure[0] > 0, 1, np.where(sure[1] == 0, 0, ((q - .1) / .8).clip(0, 1))).astype(np.float32)
    return cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR)


def clean_edges(fore, keep):
    """Replace old-background colour bleeding into edge pixels with colour from inside the subject."""
    solid = (keep > .97).astype(np.float32)
    s = max(1.5, max(keep.shape) * .003)
    near = cv2.GaussianBlur(fore * solid[..., None], (0, 0), s) / (cv2.GaussianBlur(solid, (0, 0), s)[..., None] + 1e-3)
    ok = (cv2.GaussianBlur(solid, (0, 0), s) > .02)[..., None]
    t = ((1 - keep) * 1.2).clip(0, 1)[..., None]
    return np.where(ok, fore * (1 - t) + near * t, fore)
