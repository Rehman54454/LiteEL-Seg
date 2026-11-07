"""The single TEST evaluation of push55, run after every validation-only decision has been written
(outputs/logs/push55/val_*.json, selection.json). Nothing here feeds back into a choice.

  python scripts/push55_test.py

Each entry -> outputs/logs/push55/test/<name>.json (final_test: native resolution, EMA weights, efficiency);
existing files are kept, so the script can be re-run after a crash. Groups -> outputs/logs/push55/test_groups.json.
"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.engine.evaluator import final_test  # noqa: E402
from src.utils.config import load_train_config  # noqa: E402
from src.utils.logger import abspath  # noqa: E402

P = abspath("outputs/logs/push55")
CK = abspath("outputs/checkpoints")
SEEDS = ["", "_s43", "_s44"]


def bias_arg(b):
    return [f"eval.logit_bias=[0, 0, 0, {float(b)}, 0]"] if b else []


def main():
    sel = json.load(open(os.path.join(P, "selection.json")))
    va = json.load(open(os.path.join(P, "val_final_e6.json")))["decisions"]
    fam, combo = sel["family"], sel["final_combination"]
    jobs, groups = [], {}

    def add(group, name, cfg, ckpt, over=()):
        jobs.append((name, cfg, ckpt, list(over)))
        groups.setdefault(group, []).append(name)

    e6 = "configs/train/final_e6.yaml"
    for s in SEEDS:  # reference, re-evaluated with the same code path
        add("final_e6", f"final_e6{s}", e6, f"{CK}/final_e6{s}/last.pt")
    if va["bias_helps"]:
        for s in SEEDS:
            add(f"A2: final_e6 + interconnect bias b={va['chosen_bias']}", f"A2_bias_final_e6{s}", e6,
                f"{CK}/final_e6{s}/last.pt", bias_arg(va["chosen_bias"]))
    for s in SEEDS:
        add("A3: final_e6 + flip TTA (h+v)", f"A3_tta_final_e6{s}", e6, f"{CK}/final_e6{s}/last.pt", ["eval.tta_flip=true"])
    for k in ("uniform", "uniform_bn", "greedy"):
        add(f"A1: soup {k}", f"A1_soup_{k}", e6, f"{CK}/push55/final_e6_soup_{k}.pt")
    if va["soup_bias"]:
        add(f"A1+A2: soup {va['best_soup']} + bias b={va['soup_bias']}", f"A1A2_soup_{va['best_soup']}", e6,
            f"{CK}/push55/final_e6_soup_{va['best_soup']}.pt", bias_arg(va["soup_bias"]))
    for r in ("lovasz_ft", "long200", "inter_cap20"):
        add(f"B: {r} (seed 42)", r, f"configs/train/{r}.yaml", f"{CK}/{r}/last.pt")
    if sel["run_seeds"]:
        w = sel["b_winner"]
        for s in SEEDS:
            add(f"B winner: {w}, 3 seeds", f"{w}{s}", f"configs/train/{w}.yaml",
                f"{CK}/{w}{s}/last.pt")
    fcfg = f"configs/train/{fam}.yaml"
    gname = f"FINAL: {fam}" + (f" soup {combo['soup']}" if combo["kind"] == "soup" else ", 3 seeds") + \
        (f" + interconnect bias b={combo['bias']}" if combo["bias"] else "")
    if combo["kind"] == "soup":
        add(gname, "FINAL_soup", fcfg, f"{CK}/push55/{fam}_soup_{combo['soup']}.pt", bias_arg(combo["bias"]))
    else:
        for s in SEEDS:
            add(gname, f"FINAL{s or '_s42'}", fcfg, f"{CK}/{fam}{s}/last.pt", bias_arg(combo["bias"]))

    os.makedirs(os.path.join(P, "test"), exist_ok=True)
    with open(os.path.join(P, "test_groups.json"), "w") as f:
        json.dump(groups, f, indent=2)
    for name, cfg_path, ckpt, over in jobs:
        out = os.path.join(P, "test", f"{name}.json")
        if os.path.exists(out):
            continue
        cfg = load_train_config(cfg_path, ["train.deterministic=false", "train.num_workers=2"] + over)
        print(f"=== {name}: {os.path.relpath(ckpt, ROOT)} {over}", flush=True)
        final_test(cfg, ckpt, out)
        torch.cuda.empty_cache()
    print("test evaluation finished")


if __name__ == "__main__":
    main()
