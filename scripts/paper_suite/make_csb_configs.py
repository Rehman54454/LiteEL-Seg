"""Phase 4: write the CSB model / train configs (new files only). Each is the final-recipe config of the same model with
only what the class count requires changed: num_classes 4, class names, the cap vector [1, 3, 3, 10], the CSB split
and data root, and a separate class-weight cache (outputs/paper_suite/class_weights.json).

  python scripts/paper_suite/make_csb_configs.py
"""
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.paper_suite.registry import MODELS  # noqa: E402

KEYS = ["g2", "e6", "r50", "b1", "b2", "b3", "b4"]


def main():
    for k in KEYS:
        src_train = os.path.join(ROOT, MODELS[k][1])
        t = yaml.safe_load(open(src_train, encoding="utf-8-sig"))
        m = yaml.safe_load(open(os.path.join(ROOT, t["model_config"]), encoding="utf-8-sig"))
        m["model"]["num_classes"] = 4
        name = f"ps_csb_{k}"
        mpath, tpath = f"configs/model/{name}.yaml", f"configs/train/{name}.yaml"
        for p in (mpath, tpath):
            if os.path.exists(os.path.join(ROOT, p)):
                sys.exit(f"exists: {p}")
        hdr = (f"# {name}: Phase 4 (CSB dataset_20221008). Copy of {t['model_config']} with num_classes 4.\n")
        with open(os.path.join(ROOT, mpath), "w", encoding="utf-8") as f:
            f.write(hdr + yaml.safe_dump(m, sort_keys=False))
        t["run_name"], t["model_config"] = name, mpath
        t["paths"] = {"splits_dir": "data_splits/csb", "data_root": "${CSB_ROOT:-data/CSB}/prepared"}
        t.setdefault("data", {}).update({"num_classes": 4, "class_names": ["background", "crack", "gridline", "inactive"]})
        cw = t["loss"]["class_weights"]
        cw["max_ratio_to_bg"] = [1.0, 3.0, 3.0, 10.0]
        cw["cache_path"] = "outputs/paper_suite/class_weights.json"
        hdr = (f"# {name}: Phase 4, the final recipe of {MODELS[k][1]} on CSB dataset_20221008 (official train/val/test),\n"
               f"# changed only for the class count: 4 classes (background, crack, gridline, inactive), caps [1, 3, 3, 10].\n")
        with open(os.path.join(ROOT, tpath), "w", encoding="utf-8") as f:
            f.write(hdr + yaml.safe_dump(t, sort_keys=False))
        print("wrote", mpath, tpath)


if __name__ == "__main__":
    main()
