"""Evaluate checkpoints under our protocol and the PV-S3 protocol, side by side.

  python scripts/eval_protocols.py --out outputs/logs/protocol_comparison.json \
      --model stage1_best=configs/train/stage1_base.yaml:outputs/checkpoints/stage1_base/best.pt \
      --model ...  [--infer native s299]

Eval sets:
  ucf_test         our test split (UCF-EL test_images.csv, 2,289 cells)
  pvs3_val         PV-S3 "validation" list, cells with a UCF-EL mask (2,202; see scripts/make_pvs3_split.py)
  pvs3_val_ucftest the part of pvs3_val that is in UCF-EL test (437) -> unseen by models trained on UCF train
One confusion matrix per (model, set, inference mode); both protocols are computed from it
(src/metrics/segmentation_metrics.py: ConfusionMatrix.compute, pvs3_metrics).
"""
import argparse
import copy
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.dataset import build_dataset, build_loader  # noqa: E402
from src.engine.evaluator import AMP_DTYPES, evaluate, load_ema_model, pvs3_to_json  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SETS = {"ucf_test": ("data_splits/ucf_el", "test", None),
        "pvs3_val": ("data_splits/pvs3", "val", None),
        "pvs3_val_ucftest": ("data_splits/pvs3", "val", "test")}


def ours_json(res, names):
    return {"mIoU_4": res["mIoU_4"], "iou": dict(zip(names, map(float, res["iou"]))),
            "precision": dict(zip(names, map(float, res["precision"]))),
            "recall": dict(zip(names, map(float, res["recall"])))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="label=train_config:checkpoint")
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--infer", nargs="*", default=["native", "s299"])
    ap.add_argument("--out", default="outputs/logs/protocol_comparison.json")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    out_path = abspath(args.out)
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for spec in args.model:
        label, rest = spec.split("=", 1)
        cfg_path, ckpt = rest.rsplit(":", 1)  # relative paths (no drive letter in the checkpoint path)
        base = load_train_config(cfg_path, ["train.deterministic=false", "train.num_workers=4"] + args.set)
        model, ck = load_ema_model(base, abspath(ckpt))
        names = base["data"]["class_names"]
        results[label] = {"config": cfg_path, "checkpoint": ckpt, "epoch": ck["epoch"], "sets": {}}
        for set_name in args.sets:
            splits_dir, split, src = SETS[set_name]
            for mode in args.infer:
                cfg = copy.deepcopy(base)
                cfg["paths"]["splits_dir"] = splits_dir
                cfg["eval"]["infer_short"] = int(mode[1:]) if mode.startswith("s") else None  # native | s299 | s448
                idx = None
                if src:
                    df = pd.read_csv(os.path.join(abspath(splits_dir), f"{split}.csv"))
                    idx = np.flatnonzero(df["src_split"].to_numpy() == src)
                ds = build_dataset(cfg, split, train=False, eval_mode="native", indices=idx)
                dl = build_loader(cfg, ds, train=False, eval_mode="native")
                res = evaluate(model, dl, cfg["data"]["num_classes"], cfg["data"]["ignore_index"],
                               AMP_DTYPES[cfg["train"]["amp_dtype"]], False, infer_short=cfg["eval"]["infer_short"])
                entry = {"n_images": len(ds), "ours": ours_json(res, names),
                         "pvs3": pvs3_to_json(res["pvs3"], names),
                         "pvs3_count128": pvs3_to_json(res["pvs3_count128"], names),
                         "confusion_matrix": res["confusion"].tolist(), "ignore_pred": res["ignore_pred"].tolist()}
                results[label]["sets"][f"{set_name}/{mode}"] = entry
                f = lambda d: " ".join(f"{100 * v:5.1f}" for v in list(d.values())[1:])
                print(f"{label:<22}{set_name:<17}{mode:<7}n={len(ds):<5} ours {100 * res['mIoU_4']:5.2f} [{f(entry['ours']['iou'])}]"
                      f" | pvs3 {100 * res['pvs3']['mIoU_4']:5.2f} [{f(entry['pvs3']['iou'])}]"
                      f" | pvs3+128 {100 * res['pvs3_count128']['mIoU_4']:5.2f}", flush=True)
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
