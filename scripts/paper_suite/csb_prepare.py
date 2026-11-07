"""Phase 4: CSB dataset_20221008 -> the layout our data pipeline reads (copy only; the download stays untouched).

  $CSB_ROOT/prepared/data/{train,val,test}/{images,annotations}/<name>.png
  data_splits/csb/{train,val,test}.csv   (imagename, annotatedname, src_split, module, cell, px_0..px_3, px_ignore)

Split: the benchmark's own train / val / test folders, used as given (the train folder includes the dataset's own
flip / mirror / rotate copies of each original). Classes (PREREGISTRATION.md, Phase 4): crack (label 14) -> 1,
gridline (15) -> 2, inactive (11) -> 3, every other label -> 0 (background). The masks are fully labelled (no ignore).
`module` = source + module id (e.g. ARTS_00002), `cell` = the original image stem (augmentation prefix removed).

  python scripts/paper_suite/csb_prepare.py
"""
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSB_ROOT = os.environ.get("CSB_ROOT", os.path.join(ROOT, "data", "CSB"))  # CSB data folder
SRC = os.path.join(CSB_ROOT, "dataset_20221008")
DST = os.path.join(CSB_ROOT, "prepared", "data")
SPL = os.path.join(ROOT, "data_splits", "csb")
MAP = {14: 1, 15: 2, 11: 3}
NAMES = ["background", "crack", "gridline", "inactive"]


def main():
    os.makedirs(SPL, exist_ok=True)
    lut = np.zeros(256, np.uint8)
    for src, dst in MAP.items():
        lut[src] = dst
    summary = {}
    for split in ("train", "val", "test"):
        rows = []
        for d in ("images", "annotations"):
            os.makedirs(os.path.join(DST, split, d), exist_ok=True)
        for name in sorted(os.listdir(os.path.join(SRC, f"el_images_{split}"))):
            img = Image.open(os.path.join(SRC, f"el_images_{split}", name))
            raw = np.array(Image.open(os.path.join(SRC, f"el_masks_{split}", name)))
            assert raw.ndim == 2 and raw.shape == (img.height, img.width), (name, raw.shape, img.size)
            m = lut[raw]
            shutil.copyfile(os.path.join(SRC, f"el_images_{split}", name), os.path.join(DST, split, "images", name))
            Image.fromarray(m).save(os.path.join(DST, split, "annotations", name))
            cell = re.sub(r"^(flip|mirror|rotate)_", "", os.path.splitext(name)[0])
            counts = np.bincount(m.ravel(), minlength=4)
            rows.append({"imagename": name, "annotatedname": name, "src_split": split,
                         "module": "_".join(cell.split("_")[:2]), "cell": cell, "width": img.width, "height": img.height,
                         **{f"px_{k}": int(counts[k]) for k in range(4)}, "px_ignore": 0})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(SPL, f"{split}.csv"), index=False)
        tot = df[[f"px_{k}" for k in range(4)]].sum()
        summary[split] = {"images": len(df), "originals": int((df["cell"] == df["imagename"].str[:-4]).sum()),
                          "modules": int(df["module"].nunique()),
                          "pixel_pct": {NAMES[k]: float(100 * tot.iloc[k] / tot.sum()) for k in range(4)},
                          "images_with_class": {NAMES[k]: int((df[f"px_{k}"] > 0).sum()) for k in range(4)},
                          "size_min": [int(df["height"].min()), int(df["width"].min())],
                          "size_max": [int(df["height"].max()), int(df["width"].max())]}
    tr, te = (pd.read_csv(os.path.join(SPL, f"{s}.csv")) for s in ("train", "test"))
    summary["test_modules_also_in_train"] = int(te["module"].isin(set(tr["module"])).sum())
    summary["test_cells_also_in_train"] = int(te["cell"].isin(set(tr["cell"])).sum())
    with open(os.path.join(SPL, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
