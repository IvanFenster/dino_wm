# [ARPL-WM] Did the smoke tests of slurm/drone_encoders.sh pass? Prints one row per variant, exits 1 if a variant to train failed.
# Uses only the standard library, so it runs on a login node without the conda env. New for this fork.
# A run passes when epoch 1 finished, every logged number is finite, its checkpoint exists, and (depth encoders) all
# DeFM weights were loaded: DeFM loads with strict=False, so a wrong file would silently leave random weights.
# The combined no_position run must also reach epoch 2 in a second start, which tests resuming.
# "train" marks the variants the real training uses. Only those decide the exit code and the total cost.
# loss/copy = val visual loss / copy-baseline MSE. After one tiny epoch it is only informative, not a pass condition.
# Time estimate = smoke-test speed scaled to the full packed train set. It leaves out startup, and 40 flights
# fit in memory, so it only holds when the full set is read from a fast disk (slurm/stage_data.sh). A rough guide.
import argparse, csv, glob, json, math, os, sys

p = argparse.ArgumentParser()
p.add_argument("--wm", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--stats", required=True, help="json from scripts/drone/feature_stats.py")
p.add_argument("--train", nargs="+", default=[], help="variants that will be trained")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--sample_frames", type=int, default=20, help="(num_hist + num_pred) * frameskip")
p.add_argument("--su_per_hour", type=float, default=18.7, help="A5000 with 4 CPUs")
args = p.parse_args()

stats = json.load(open(args.stats))
copy = {"dino": stats["dino"]["copy_mse"], "defm": stats["defm"]["copy_mse"]}
copy["dinodefm"] = (copy["dino"] + stats["copy_mse_defm_scaled"]) / 2   # the loss averages over both 384-D halves
info = json.load(open(f"{args.wm}/data/drone_v1/packed/train/dataset_info.json"))
samples = info["total_frames"] - info["n_episodes"] * (args.sample_frames - 1)
full_steps = 0.9 * samples / args.batch


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


ok_all, total_h = True, 0.0
print(f"{'run':16} {'train':5} {'result':7} {'val loss':>9} {'loss/copy':>9} {'GPU GB':>7} {'h/epoch':>8} {'h total':>8}  problems")
for prop in ("nopos", "full", "none"):
    for enc in ("dino", "defm", "dinodefm"):
        name = f"{enc}_{prop}"
        run = f"smoke_{args.tag}_{name}"
        out, logs = f"{args.wm}/outputs/{run}", f"{args.wm}/logs/{run}"
        bad = []
        loss = rows(f"{out}/epoch_losses.csv")
        first = loss[0] if loss else {}
        if not loss:
            bad.append("no finished epoch (not run yet, running or crashed)")
        elif not all(math.isfinite(num(v)) for r in loss for v in r.values()):
            bad.append("NaN or inf in the losses")
        if loss and not os.path.exists(f"{out}/checkpoints/model_1.pth"):
            bad.append("no checkpoint")
        if name == "dinodefm_nopos" and loss and not any(num(r.get("epoch")) == 2 for r in loss):
            bad.append("resume test has not reached epoch 2")
        text = "".join(open(f, errors="ignore").read() for f in glob.glob(f"{logs}/train_*.log"))
        if enc != "dino" and loss and not ("All keys matched successfully" in text or "missing_keys=[]" in text):
            bad.append("DeFM weights not fully loaded")
        val = num(first.get("val_z_visual_loss"))
        mem = max((num(r.get("mem_used_mib")) for f in glob.glob(f"{logs}/gpu_*.csv") for r in rows(f)
                   if math.isfinite(num(r.get("mem_used_mib")))), default=math.nan) / 1024
        t = next(iter(rows(f"{logs}/epoch_timing.csv")), {})
        steps, speed = num(t.get("train_steps")), num(t.get("train_it_per_s"))
        h = (full_steps / speed / 3600 + num(t.get("val_min")) / 60 * full_steps / steps) if speed > 0 and steps > 0 else math.nan
        if math.isfinite(h) and name in args.train:
            total_h += h * args.epochs
        if name in args.train:
            ok_all &= not bad
        print(f"{name:16} {'yes' if name in args.train else '':5} {'ok' if not bad else 'not ok':7} {val:9.4f} {val / copy[enc]:9.2f} {mem:7.1f} {h:8.2f} "
              f"{h * args.epochs:8.1f}  {'; '.join(bad)}")
print(f"\nThe {len(args.train)} runs to train, at {args.epochs} epochs: about {total_h:.0f} GPU hours, {total_h * args.su_per_hour:.0f} SU "
      "(variants without a timing are not counted). A run longer than 24 h needs `train` submitted again to resume.")
print("READY TO TRAIN" if ok_all else "NOT READY: read slurm/logs/drone_smoke_<job id>.out")
sys.exit(0 if ok_all else 1)
