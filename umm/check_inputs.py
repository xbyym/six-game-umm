"""Read-only input checks for the published six-game UMM recipe, without CUDA inference."""
import argparse
import json
import shutil
from collections import Counter

from runtime_paths import FFMPEG, MODELS, PROJECT, RUNTIME, SPLITS
from simple_event_data import CACHE, PARENT, RUN, Recordings


def checkpoint(folder, step, optimizer=False):
    files = ["ready.json", "io-vision-readouts.pt", *(f"layer-{i:02d}.pt" for i in range(36))]
    if optimizer:
        files.append("optimizer.pt")
    missing = [f for f in files if not (folder / f).is_file() or not (folder / f).stat().st_size]
    if missing:
        raise FileNotFoundError(f"{folder} missing {missing}")
    if json.loads((folder / "ready.json").read_text())["step"] != step:
        raise ValueError(f"Expected step {step} in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["native", "causal", "attention"], default="native")
    args = parser.parse_args()
    if not shutil.which(FFMPEG):
        raise FileNotFoundError("Set FFMPEG or add ffmpeg to PATH")
    for path in [MODELS / "Wan2.2_VAE.pth", MODELS / "Qwen2.5-VL-ViT/config.json",
                 MODELS / "Lance_3B_Video/model.safetensors", MODELS / "Lance_3B_Video/llm_config.json",
                 MODELS / "Lance_3B_Video/tokenizer.json", RUNTIME / "assets/art/background-atlas.png",
                 RUNTIME / "assets/takes", RUNTIME / "dataset-v2/episodes.jsonl"]:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.stage == "native":
        checkpoint(PARENT, 10000)
    else:
        if args.stage == "causal":
            checkpoint(RUN / "checkpoints/step-014000", 14000, optimizer=True)
            reference = RUN / "review-inputs/six-game-expanded-training/recorded-episodes.json"
            if not reference.is_file():
                raise FileNotFoundError(f"{reference}: run prepare_causal.py --references")
        else:
            checkpoint(RUN.parent / "umm_causal_from14000/checkpoints/step-015000", 15000)
        config = json.loads((RUN / "config.json").read_text())
        if config.get("remaining_four_from") != 12001:
            raise ValueError("Expected the reference 14k training config with expansion at 12001")

    data = Recordings(None, remaining_four=True)
    train = data.splits["train"]
    layouts = Counter(game for game, group in {(r["game"], r["group"]) for r in train})
    episodes = {r["source"]["episode"] for r in train}
    aligned = [r for r in train if r["source"]["frame"] % 8 == 0]
    print("Train layouts", dict(sorted(layouts.items())))
    print(f"{len(episodes)} episodes, {len(train)} native blocks, {len(aligned)} causal targets")
    if len(layouts) != 6 or set(layouts.values()) != {96} or (len(episodes), len(train), len(aligned)) != (2880, 22560, 17280):
        raise ValueError("Training manifest differs from the reference run")
    expected = json.loads((PROJECT / "configs/umm_event_simple_from10000.json").read_text())
    keys = [row["id"] for pair in data.audit_pairs("train", 3) for row in pair]
    if keys != expected["fit_ids"]:
        raise ValueError("Fixed training examples differ from the reference run")
    for path in sorted(SPLITS.glob("*.json")):
        for split, games in json.loads(path.read_text()).items():
            rows = {r["id"]: r for r in data.splits[split]}
            for game, ids in games.items():
                for key in ids:
                    a, b = rows[key], rows[key.replace("-r0-", "-r1-")]
                    if a["game"] != game or a["input"]["actions"] != b["input"]["actions"] or a["input"]["rule"] == b["input"]["rule"] or a["input"]["image"] != b["input"]["image"]:
                        raise ValueError(f"Unmatched pair in {path}: {key}")
    if args.stage != "native":
        missing = sum(not (CACHE / (r["id"] + ".pt")).is_file() for r in aligned)
        if missing:
            raise FileNotFoundError(f"{missing} missing training latents. Run prepare_causal.py --cache")
    print("PASS", args.stage)


if __name__ == "__main__":
    main()
