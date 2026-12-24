"""Makes the neutral, unedited-looking pictures the look recogniser learns from."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.ai import Engine

SCENES = """a city street with parked cars at midday|a wooden pier on a calm lake|a green forest path|a snowy mountain ridge under blue sky|a sandy beach with waves
a bowl of fruit on a kitchen table|a cup of coffee and a croissant|a plate of pasta with tomato sauce|fresh vegetables at a market stall|a birthday cake on a table
a golden retriever sitting on grass|a tabby cat on a sofa|a horse in a meadow|a parrot on a branch|sheep on a hillside
a modern living room with a grey sofa|a white kitchen with wooden counters|a home office desk with a laptop|a bathroom with blue tiles|a library with tall bookshelves
a red brick apartment building|a glass office tower|an old stone church|a colourful row of houses by a canal|a suspension bridge over a river
a field of sunflowers|a lavender field in summer|a rose bush close up|autumn trees with orange leaves|a cactus garden in the desert
a bicycle leaning on a wall|a vintage blue car on a road|a sailing boat on the sea|a yellow tram in a street|a train at a station platform
a woman in a denim jacket in a park, seen from the side|a man with a beard in a cafe|two hikers with backpacks on a trail, from behind|a child's toys on a carpet|a cyclist on a country road, from behind
a rocky coastline with cliffs|rice terraces in a green valley|a waterfall in a jungle|sand dunes under clear sky|a frozen river in winter
a night street with shop signs|a sunset over the ocean|a foggy morning in a valley|a rainy street with umbrellas|a campfire at dusk
a wall of graffiti|a stack of folded clothes|ceramic vases on a shelf|a guitar on a wooden floor|a workshop table with tools
a football pitch with floodlights|a swimming pool from above|a playground with a red slide|a farm with a red barn|vineyards on rolling hills
a black motorcycle in a garage|a white sneaker on concrete|a watch on dark fabric|a green glass bottle on a windowsill|a pile of old books
an airplane wing above clouds|a harbour with fishing boats|a narrow alley with laundry lines|a greenhouse full of plants|a stone bridge in a park""".replace("\n", "|").split("|")

if __name__ == "__main__":
    out = ROOT / "models" / "looks" / "photos"
    out.mkdir(parents=True, exist_ok=True)
    e = Engine(); e._load_flux()
    t = time.time()
    text = [f"An ordinary unedited photograph of {s}. Natural true-to-life colours, neutral white balance, normal contrast, straight out of camera." for s in SCENES]
    e.prepare(text)
    for i, s in enumerate(text):
        p = out / f"{i:02}.jpg"
        if not p.exists():
            e.imagine(s, 384, 384, seed=i).save(p, quality=94)
    print(len(SCENES), "photos in", round(time.time() - t), "s")
