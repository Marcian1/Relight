"""Trains the look recogniser and reports accuracy on photos it never saw."""
import sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import looks, presets
from app.develop import internal, to_oklab, tone_color

DEV = "cpu" if "--cpu" in sys.argv or not torch.cuda.is_available() else "cuda"
torch.set_num_threads(8)
torch.manual_seed(0)
files = sorted((ROOT / "models" / "looks" / "photos").glob("*.jpg"))
px = torch.cat([looks.sample_pixels(np.array(Image.open(f).convert("RGB")), 4096, i) for i, f in enumerate(files)], 1).to(DEV)
test = torch.arange(len(files), device=DEV) % 5 == 0
LIB = presets.library()
LIB = [p for p in LIB if p["builtin"]]
SPREAD = dict(exposure=.45, contrast=.25, highlights=.3, shadows=.3, whites=.15, blacks=.2, temp=.25, tint=.13, vibrance=.25, saturation=.25, fade=.35, sh_a=.2, sh_b=.2, hi_a=.17, hi_b=.17)

def draw(b):
    """Random looks: free combinations, plus variations on real presets."""
    v = torch.zeros(b, len(looks.PREDICT), device=DEV)
    for i, k in enumerate(looks.PREDICT):
        if k != "bw":
            v[:, i] = torch.randn(b, device=DEV) * SPREAD.get(k, .22) * (torch.rand(b, device=DEV) < (.6 if k in SPREAD else .3))
    known = torch.zeros(len(LIB), len(looks.PREDICT), device=DEV)
    for j, p in enumerate(LIB):
        for k, val in internal(p["params"]).items():
            if k in looks.PREDICT: known[j, looks.PREDICT.index(k)] = val
    pick = torch.rand(b, device=DEV) < .4
    v = torch.where(pick[:, None], known[torch.randint(len(LIB), (b,), device=DEV)] * (.6 + .6 * torch.rand(b, 1, device=DEV)) + v * .15, v)
    i = looks.PREDICT.index("bw")
    v[:, i] = torch.where(pick, (v[:, i] > .3).float(), (torch.rand(b, device=DEV) < .08).float())
    f = looks.PREDICT.index("fade"); v[:, f] = v[:, f].abs()
    v[torch.rand(b, device=DEV) < .08] = 0
    return v.clamp(-1, 1)

def params(v): return {k: v[:, i:i + 1] for i, k in enumerate(looks.PREDICT)}
def jitter(x):
    """Real photos differ in exposure and white balance before anyone edits them."""
    b = x.shape[1]; r = lambda s: torch.randn(b, 1, device=DEV) * s
    return tone_color(x, dict(exposure=r(.15), temp=r(.05), tint=r(.03), contrast=r(.06), saturation=r(.06)))

@torch.no_grad()
def batch(pool, b):
    x = px[:, pool[torch.randint(len(pool), (b,), device=DEV)]][:, :, torch.randperm(4096, device=DEV)[:1024]]
    v = draw(b); return looks.features(tone_color(jitter(x), params(v))), v

t = time.time()
def train(pool, steps):
    f, _ = batch(pool, 2048)
    net = looks.Net(f.shape[1], f.mean(0), f.std(0) + 1e-3).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps)
    grid = looks.chart(DEV)[:, None]; bw = looks.PREDICT.index("bw")
    rest = torch.ones(len(looks.PREDICT), device=DEV); rest[bw] = 0
    fx = lambda d, b: to_oklab(tone_color(grid.expand(-1, b, -1), d))
    for i in range(steps):
        if i % 100 == 0: print("step", i, round(time.time() - t), "s", flush=True)
        f, v = batch(pool, 256); o = net(f); d = looks.as_core(o)
        loss = (fx(d, 256) - fx(params(v), 256)).abs().mean() * 12 + ((o - v).abs() * rest).mean() * .5 \
            + torch.nn.functional.binary_cross_entropy_with_logits(o[:, bw], v[:, bw]) * .3
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    return net.eval()

@torch.no_grad()
def score(net, train_idx, test_idx):
    clouds = [looks.features(tone_color(px[:, train_idx], {k: v for k, v in internal(p["params"], DEV).items()})) for p in [{"params": {}}] + LIB]
    top1 = top3 = n = 0; de = []; de0 = []; wrong = {}
    grid = looks.chart(DEV)
    for j, p in enumerate([{"params": {}, "name": "No preset"}] + LIB):
        core = internal(p["params"], DEV)
        f = looks.features(tone_color(px[:, test_idx], core))
        order = looks.posterior(clouds, f).argsort(1, descending=True)
        top1 += (order[:, 0] == j).sum().item(); top3 += (order[:, :3] == j).any(1).sum().item(); n += len(f)
        miss = (order[:, 0] != j).sum().item()
        if miss: wrong[p["name"]] = miss
        true = to_oklab(tone_color(grid, core)); zero = to_oklab(grid)
        d = looks.as_core(net(f), hard=True)
        got = to_oklab(tone_color(grid[:, None].expand(-1, len(f), -1), d))
        de.append((got - true[:, None]).pow(2).sum(0).sqrt().mean().item()); de0.append((zero - true).pow(2).sum(0).sqrt().mean().item())
    print(f"held-out photos: {len(test_idx)}  preset top-1 {top1/n:.1%}  top-3 {top3/n:.1%} of {len(LIB)+1} choices")
    print(f"slider estimate: colour error {np.mean(de):.3f} versus {np.mean(de0):.3f} with no estimate"); print("misses per preset:", wrong)

steps = int(next((a for a in sys.argv[1:] if a.isdigit()), 150))      # more steps memorise the photos
tr, te = torch.where(~test)[0], torch.where(test)[0]
net = train(tr, steps); print("trained in", round(time.time() - t), "s"); score(net, tr, te)
if "--split" in sys.argv: torch.save({k: v.cpu() for k, v in net.state_dict().items()}, sys.argv[-1])
if "--no-save" not in sys.argv:
    looks.MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "bank": (px[:, :, :1536].cpu() * 255).round().byte()}, looks.MODEL); print("saved")
