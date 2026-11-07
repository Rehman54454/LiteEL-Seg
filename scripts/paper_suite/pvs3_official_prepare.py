"""Phase 3 faithfulness check: build a workspace in which the OFFICIAL PV-S3 code runs unmodified (copy only).

$PVS3_WORKSPACE/                 (cwd for the run)
  PV-S3/main/...                             verbatim copy of $PVS3_ROOT/main (main.py:165 opens PV-S3/main/configs/...)
  main/DataLoader/el_splits/                 split lists read by Dataloader/pvs3.py:40-42 (relative to the cwd)
     <N>_train_supervised.txt, <N>_train_unsupervised.txt (same list = 100 % labels), val.txt
  dataset/EL/UCFSolar/{images,annotations}/{training,validation}/   (config data_dir; pvs3.py:50,56)
  VocCode/Model/Deeplabv3_plus/Backbones/pretrained/resnet50.pth    (EntireModel.py:8; downloaded separately)

Lists = data_splits/pvs3 (their train / val lists restricted to cells with a UCF mask). Images are the UCF RGB jpgs,
copied unchanged. Masks: UCF ignore 128 -> 0, because their code uses 0 as the ignore index (pvs3.py:68) and a value of
128 would be an invalid class for the 5-class cross-entropy. Dataset/ is only read.

  python scripts/paper_suite/pvs3_official_prepare.py
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(ROOT, "data", "UCF-EL-Defect"))  # UCF-EL-Defect repository root
PVS3_ROOT = os.environ.get("PVS3_ROOT", os.path.join(ROOT, "third_party", "PV-S3", "upstream"))  # clone of abj247/PV-S3
PVS3_WORKSPACE = os.environ.get("PVS3_WORKSPACE", os.path.join(ROOT, "data", "pvs3_official_workspace"))
WS = PVS3_WORKSPACE
DATA = os.path.join(DATA_ROOT, "training", "data")
SPL = os.path.join(ROOT, "data_splits", "pvs3")


def main():
    code = os.path.join(WS, "PV-S3", "main")
    if not os.path.exists(code):
        shutil.copytree(os.path.join(PVS3_ROOT, "main"), code)
    lists = os.path.join(WS, "main", "DataLoader", "el_splits")
    os.makedirs(lists, exist_ok=True)
    os.makedirs(os.path.join(WS, "VocCode", "Model", "Deeplabv3_plus", "Backbones", "pretrained"), exist_ok=True)
    summary = {}
    for split, sub in (("train", "training"), ("test", "validation")):  # splits_pvs3 test.csv = their val list
        df = pd.read_csv(os.path.join(SPL, f"{split}.csv"))
        img_dir = os.path.join(WS, "dataset", "EL", "UCFSolar", "images", sub)
        ann_dir = os.path.join(WS, "dataset", "EL", "UCFSolar", "annotations", sub)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(ann_dir, exist_ok=True)
        lines, n128 = [], 0
        for r in df.itertuples():
            stem = os.path.splitext(r.imagename)[0]
            src_img = os.path.join(DATA, r.src_split, "images", r.imagename)
            dst_img = os.path.join(img_dir, r.imagename)
            dst_ann = os.path.join(ann_dir, stem + ".png")
            if not os.path.exists(dst_img):
                shutil.copyfile(src_img, dst_img)
            if not os.path.exists(dst_ann):
                m = np.array(Image.open(os.path.join(DATA, r.src_split, "annotations", r.annotatedname)))
                assert set(np.unique(m)) <= {0, 1, 2, 3, 4, 128}, (r.annotatedname, np.unique(m))
                n128 += int((m == 128).any())
                m[m == 128] = 0
                Image.fromarray(m.astype(np.uint8)).save(dst_ann)
            lines.append(f"/images/{sub}/{r.imagename} /annotations/{sub}/{stem}.png")
        summary[sub] = {"images": len(lines), "masks_with_128_mapped_to_0": n128}
        if split == "train":
            n = len(lines)
            for kind in ("supervised", "unsupervised"):
                with open(os.path.join(lists, f"{n}_train_{kind}.txt"), "w") as f:
                    f.write("\n".join(lines) + "\n")
            summary["labeled_examples"] = n
        else:
            with open(os.path.join(lists, "val.txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
    with open(os.path.join(WS, "workspace_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(main())
