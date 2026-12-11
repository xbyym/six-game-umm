"""Prepare the latent cache and matched references consumed by the 15k causal run."""
import argparse
import json
import os

import cv2
import torch

from runtime_paths import SPLITS
from simple_event_data import CACHE, RUN, Recordings


@torch.inference_mode()
def build_cache():
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    data = Recordings(None, remaining_four=True)
    rows = data.splits["train"][rank::world]
    missing = [row for row in rows if not (CACHE / (row["id"] + ".pt")).is_file()]
    print(f"rank {rank}: {len(missing)} missing of {len(rows)}", flush=True)
    if missing:
        from joint import Codec

        data.codec = Codec(torch.device("cuda", rank))
        data.codec.vae.model.requires_grad_(False).eval()
        for row in missing:
            data.item(row)


def references():
    from six_game_expanded_training import prepare

    data = Recordings(None, remaining_four=True)
    rows = {row["id"]: row for row in data.splits["train"]}
    dest = RUN / "review-inputs" / "six-game-expanded-training"
    dest.mkdir(parents=True, exist_ok=True)
    prepare(dest, data, rows)
    if json.loads((dest / "selection.json").read_text()) != json.loads((SPLITS / "expanded-train.json").read_text()):
        raise ValueError("Expanded layouts differ from the fixed evaluation panel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--cache", action="store_true", help="Run under single-node torchrun")
    commands.add_argument("--references", action="store_true", help="Run once on CPU")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.cache:
        build_cache()
    else:
        references()
