"""Downloads the two demo models (~5.6 GB) into ./models, pinned to fixed revisions."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent / "models"
LOCK = ROOT / "revisions.json"
MODELS = {
    "flux-base": ("black-forest-labs/FLUX.2-klein-4B",
                  ["model_index.json", "transformer/config.json", "vae/*", "scheduler/*", "tokenizer/*"]),
    "flux-gguf": ("unsloth/FLUX.2-klein-4B-GGUF", ["flux-2-klein-4b-Q4_K_M.gguf"]),
    "text-encoder": ("unsloth/Qwen3-4B-bnb-4bit", ["*.json", "model.safetensors"]),
    "sam2": ("facebook/sam2.1-hiera-small", ["*.json", "model.safetensors"]),
}

def main():
    ROOT.mkdir(exist_ok=True)
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    for name, (repo, _) in MODELS.items():
        lock.setdefault(name, HfApi().model_info(repo).sha)
    LOCK.write_text(json.dumps(lock, indent=2))

    def get(name):
        repo, files = MODELS[name]
        snapshot_download(repo, revision=lock[name], allow_patterns=files, local_dir=ROOT / name)
        print("ready:", name, flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, MODELS))

if __name__ == "__main__":
    main()
