"""Makes the test images in ./samples, grouped by the feature each one suits."""
import sys, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import presets
from app.develop import develop, to_array, to_tensor

L, P, Q = (1344, 896), (896, 1344), (1088, 1088)
PHOTOS = {
    "remove/beach-ball": (L, "a wide sandy beach with gentle waves and wet sand, one red and white beach ball lying on the sand in the middle ground, late morning light"),
    "remove/traffic-cone": (L, "a cobblestone old town street with stone houses and flower boxes, one orange traffic cone standing in the middle of the street, soft daylight"),
    "remove/lake-rowboat": (L, "a still mountain lake reflecting pine forest and peaks, one small wooden rowboat floating on the water, morning"),
    "remove/meadow-bin": (L, "a green park lawn with a gravel path and oak trees, one ugly blue plastic rubbish bin standing on the grass, sunny day"),
    "replace/armchair": (L, "a bright living room with wooden floor, white walls, a window on the left and one green velvet armchair standing in the middle, a small rug"),
    "replace/table-vase": (L, "a rustic wooden dining table by a window with one white ceramic vase with tulips on it, blurred kitchen behind, side light"),
    "replace/desk-mug": (L, "a tidy wooden desk with a closed notebook, a pen, and one yellow coffee mug, a plain wall behind, window light from the right"),
    "background/dog": (L, "a border collie sitting on a lawn in a garden with a wooden fence behind, full body, looking at the camera, sharp focus"),
    "background/teapot": (Q, "a glossy blue ceramic teapot standing on a cluttered kitchen counter, full object visible, sharp focus"),
    "background/man-in-coat": (P, "a man in his forties with a short beard wearing a brown wool coat, standing in an office corridor, waist-up portrait, sharp focus, soft light"),
    "background/sneaker": (L, "one white and orange running shoe on a grey carpet, side view, full object visible, sharp focus"),
    "looks/harbour": (L, "a small fishing harbour with colourful boats, stone quay and houses on a hill, blue sky with light clouds"),
    "looks/forest-road": (L, "a road curving through a green forest with ferns, one parked red car, daylight"),
    "looks/cafe": (L, "a cafe terrace with wooden tables, striped awning, plants in pots and brick wall, daylight"),
}
LOOKS = {"harbour": "Teal & orange", "forest-road": "Moody forest", "cafe": "Faded film"}

if __name__ == "__main__":
    out = ROOT / "samples"
    from app.ai import Engine
    e = Engine(); e._load_flux(); t0 = time.time()
    say = lambda t: f"A photograph of {t}. Natural colours, realistic detail, shot on a full-frame camera."
    e.prepare([say(t) for _, t in PHOTOS.values()])
    for i, (name, (size, text)) in enumerate(PHOTOS.items()):
        p = out / (name + ("-original" if name.startswith("looks/") else "") + ".jpg")
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            e.imagine(say(text), *size, seed=40 + i).save(p, quality=95, subsampling=0)
    for name, look in LOOKS.items():
        im = np.array(Image.open(out / f"looks/{name}-original.jpg").convert("RGB"))
        slug = look.lower().replace(" & ", "-").replace(" ", "-")
        Image.fromarray(to_array(develop(to_tensor(im), presets.BUILTIN[look]))).save(out / f"looks/{name}-{slug}.jpg", quality=95, subsampling=0)
    # One photo that carries its settings the way Lightroom exports do, and one preset file to import.
    im = np.array(Image.open(out / "looks/harbour-original.jpg").convert("RGB"))
    mine = dict(exposure=.2, contrast=12, temp=18, highlights=-30, shadows=25, sat_blue=-25, shadow_hue=210, shadow_sat=18, high_hue=40, high_sat=20)
    xmp = presets.to_xmp("Harbour evening", mine)
    Image.fromarray(to_array(develop(to_tensor(im), mine))).save(out / "looks/harbour-with-lightroom-settings.jpg", quality=95, xmp=xmp.encode())
    (out / "looks/Harbour evening.xmp").write_text(xmp, "utf-8")
    print("samples ready in", round(time.time() - t0), "s")
