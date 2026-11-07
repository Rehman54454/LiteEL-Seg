"""Create data_splits/ucf_el/{train,val,test}.csv.

- test.csv  = official test_images.csv (untouched rows, plus metadata columns)
- train/val = official train_images.csv split by physical module (~10% val), seeded,
              with val guaranteed to contain interconnect (3) and corrosion (4) pixels.
Each CSV gets: imagename, annotatedname, src_split, module, cell, px_0..px_4, px_ignore.
"""
import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.split import (cell_id, class_pixel_percentages, grouped_val_split,  # noqa: E402
                            module_id, pixel_stats)
from src.utils.logger import abspath, get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    log = get_logger("make_val_split", cfg["paths"]["logs_dir"])
    p, d, s = cfg["paths"], cfg["data"], cfg["split"]
    data_root = abspath(p["data_root"])
    out_dir = abspath(p["splits_dir"])
    os.makedirs(out_dir, exist_ok=True)

    tr = pd.read_csv(abspath(p["official_train_csv"])).assign(src_split="train")
    te = pd.read_csv(abspath(p["official_test_csv"])).assign(src_split="test")
    log.info("official train %d rows, official test %d rows; reading masks for pixel stats...", len(tr), len(te))
    tr = pixel_stats(tr, data_root, d["num_classes"], d["ignore_index"])
    te = pixel_stats(te, data_root, d["num_classes"], d["ignore_index"])

    train, val = grouped_val_split(tr, s["val_fraction"], s["rare_val_fraction"],
                                   rare_classes=cfg["sampler"]["rare_classes"], seed=cfg["seed"])
    splits = {"train": train, "val": val, "test": te}
    for name, df in splits.items():
        df = df.copy()
        df.insert(3, "module", df["imagename"].map(module_id))
        df.insert(4, "cell", df["imagename"].map(cell_id))
        splits[name] = df
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)

    names = d["class_names"] + ["ignore(128)"]
    cols = [f"px_{k}" for k in range(d["num_classes"])] + ["px_ignore"]
    summary = {}
    log.info("%-6s %7s %8s | %s", "split", "images", "modules", " | ".join(f"{n:>13}" for n in names))
    for name, df in splits.items():
        st = class_pixel_percentages(df, d["num_classes"])
        summary[name] = {"images": len(df), "modules": int(df["module"].nunique()),
                         "pixel_pct": {n: st["pct"][c] for n, c in zip(names, cols)},
                         "images_with_class": {n: st["images"][c] for n, c in zip(names, cols)}}
        log.info("%-6s %7d %8d | %s", name, len(df), df["module"].nunique(),
                 " | ".join(f"{st['pct'][c]:6.3f}% ({st['images'][c]:4d})" for c in cols))

    # sanity / leakage checks
    mt, mv, ms = (set(splits[k]["module"]) for k in ("train", "val", "test"))
    ct, cv_, cs = (set(splits[k]["cell"]) for k in ("train", "val", "test"))
    checks = {
        "train_val_module_overlap": len(mt & mv),
        "train_val_image_overlap": len(set(splits["train"]["imagename"]) & set(splits["val"]["imagename"])),
        "test_modules_also_in_train_or_val": f"{len(ms & (mt | mv))}/{len(ms)}",
        "test_images_from_modules_in_train_or_val": int(splits["test"]["module"].isin(mt | mv).sum()),
        "test_images_whose_physical_cell_is_in_train_or_val": int(splits["test"]["cell"].isin(ct | cv_).sum()),
        "val_fraction_of_official_train": len(splits["val"]) / len(tr),
    }
    for k, v in checks.items():
        log.info("check %s: %s", k, v)
    assert checks["train_val_module_overlap"] == 0
    assert summary["val"]["images_with_class"]["interconnect"] > 0
    assert summary["val"]["images_with_class"]["corrosion"] > 0
    summary["checks"] = checks
    with open(os.path.join(out_dir, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log.info("wrote %s", out_dir)


if __name__ == "__main__":
    main()
