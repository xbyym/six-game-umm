"""Score the actual VAE's reconstruction of the two recorded blocks on the matched six-game layouts."""
import json

import cv2
import numpy as np
import torch

import joint
from runtime_paths import SPLITS
from simple_event_audit import write_movie
from simple_event_data import CACHE, RUN, Recordings
from six_game_event_scores import score_persistence, score_split


def reconstruct(row, frames, codec):
    path = CACHE / (row['id'] + '.pt')
    if path.is_file():
        image, hold, target = torch.load(path, map_location='cpu', weights_only=True)
        assert np.array_equal(image.numpy(), frames[0])
    else:
        rgb = np.stack([cv2.resize(f, (320, 320), interpolation=cv2.INTER_CUBIC) for f in frames])
        target = codec.encode(rgb).half()[1:]
        hold = codec.encode(np.repeat(rgb[:1], 9, axis=0)).half()
    latent = torch.cat((hold[:1], target)).to(codec.device)
    return np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in codec.decode(latent)[1:]])


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(3.7 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    src = SPLITS / 'test.json'
    root = RUN / 'codec-reference/six-game-events'
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / 'selection.json'
    if not manifest.exists():
        manifest.write_bytes(src.read_bytes())
    selection = json.loads(manifest.read_text())
    assert selection == json.loads(src.read_text())
    data = Recordings(None)
    codec = joint.Codec(torch.device('cuda:0'))
    codec.vae.model.requires_grad_(False).eval()
    for split in ('train', 'test'):
        dest = root / split
        dest.mkdir(exist_ok=True)
        rows = {r['id']: r for r in data.splits[split]}
        for game, keys in selection[split].items():
            for key in keys:
                out = dest / (key + '.mp4')
                if out.exists():
                    continue
                clips = []
                for mode in (0, 1):
                    row = rows[key.replace('-r0-', f'-r{mode}-')]
                    src = row['source']
                    second = rows[src['episode'] + f"-f{src['frame'] + 8:02d}"]
                    frames = [data.frames(r) for r in (row, second)]
                    assert np.array_equal(frames[0][-1], frames[1][0])
                    decoded = [reconstruct(r, f, codec) for r, f in zip((row, second), frames)]
                    clips.append((np.concatenate([f[1:] for f in frames]), np.concatenate(decoded)))
                part = out.with_suffix('.tmp.mp4')
                write_movie(part, clips)
                part.replace(out)
            print(split, game, len(keys), flush=True)
        score_split(root, split)
        score_persistence(root, split)


if __name__ == '__main__':
    main()
