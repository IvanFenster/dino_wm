# [ARPL-WM] Token statistics of the frozen encoders on the drone data, run once before training. New for this fork.
#   python scripts/drone/feature_stats.py --data $WM/data/drone_v1/packed/train [--n_ep 100 --frameskip 5]
# Prints, for DINOv2 (RGB) and DeFM (depth), exactly as the world model encodes them (models/dino.py, models/defm.py):
#   - std of the patch tokens. depth_scale = std(DINOv2) / std(DeFM) goes into conf/encoder/dino_defm.yaml, so both
#     halves of the combined 768-D token weigh about the same in the MSE loss (same idea as scripts/depth_pilot.py).
#   - copy-baseline MSE: mean squared difference between the tokens of frame t and frame t + frameskip, i.e. the loss of
#     a model that predicts "nothing moves". Token spaces differ between encoders, so compare runs by
#     val loss / copy MSE (lower is better, 1.0 = no better than copying), not by the raw loss.
import argparse, json, os, sys

import torch
from torchvision import transforms

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from datasets.drone_dset import DroneDataset
from datasets.img_transforms import default_transform
from models.dino import DinoV2Encoder
from models.defm import DeFMEncoder

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--n_ep", type=int, default=100)
p.add_argument("--frames_per_ep", type=int, default=20)
p.add_argument("--frameskip", type=int, default=5)
p.add_argument("--img_size", type=int, default=224)
p.add_argument("--defm_weights", default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None, help="optional json file for the numbers")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
g = torch.Generator().manual_seed(args.seed)

dset = DroneDataset(args.data, transform=default_transform(args.img_size), return_depth=True,
                    depth_size=args.img_size, proprio_mode="no_position")
dino = DinoV2Encoder("dinov2_vits14", "x_norm_patchtokens").to(dev).eval()
defm = DeFMEncoder("defm_vit_s14", args.defm_weights, args.img_size).to(dev).eval()
resize = transforms.Resize((args.img_size // 16) * dino.patch_size)   # what VWorldModel does for "dino" encoders

eps = torch.randperm(len(dset), generator=g)[: args.n_ep].tolist()
stats = {"dino": [], "defm": []}
copy = {"dino": [], "defm": []}
with torch.no_grad():
    for ep in eps:
        T = int(dset.get_seq_length(ep))
        if T <= args.frameskip:
            continue
        t = torch.randint(0, T - args.frameskip, (args.frames_per_ep,), generator=g)
        frames = torch.cat([t, t + args.frameskip]).tolist()
        obs, _, _, _ = dset.get_frames(ep, frames)
        z = {"dino": dino(resize(obs["visual"].to(dev))), "defm": defm(obs["depth"].to(dev))}
        n = len(t)
        for k, v in z.items():
            stats[k].append(v[:n].float().cpu())
            copy[k].append(((v[n:] - v[:n]) ** 2).mean().item())

res = {}
for k in stats:
    tok = torch.cat(stats[k])
    res[k] = {"token_std": tok.std().item(), "token_mean_abs": tok.abs().mean().item(),
              "copy_mse": sum(copy[k]) / len(copy[k]), "n_frames": tok.shape[0]}
res["depth_scale"] = res["dino"]["token_std"] / res["defm"]["token_std"]
res["copy_mse_defm_scaled"] = res["defm"]["copy_mse"] * res["depth_scale"] ** 2
res["settings"] = vars(args)
print(json.dumps(res, indent=2))
print(f"\nPut depth_scale: {res['depth_scale']:.4f} in conf/encoder/dino_defm.yaml (or pass encoder.depth_scale=...).")
if args.out:
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
