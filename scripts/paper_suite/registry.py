"""Single source of truth for the paper-suite models: config, run names per seed, checkpoint locations.
Seeds 42-44 of G2 / final_e6 / final_r50 (and e7 s42, G2-PV-S3 s42-44) are the existing runs, read in place;
everything else lives in outputs/paper_suite/."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PS = os.path.join(ROOT, "outputs", "paper_suite")
OLD_CK = os.path.join(ROOT, "outputs", "checkpoints")
SEEDS = [42, 43, 44, 45, 46]
PS_PATHS = ["paths.checkpoints_dir=outputs/paper_suite/checkpoints", "paths.logs_dir=outputs/paper_suite/logs"]

# key: (label, train config, base run name, seeds that already exist in outputs/checkpoints)
MODELS = {
    "g2": ("LiteEL-Seg G2 (ours)", "configs/train/mnv3_os16_aspp.yaml", "mnv3_os16_aspp", (42, 43, 44)),
    "e6": ("LiteEL-Seg final_e6 (ours)", "configs/train/final_e6.yaml", "final_e6", (42, 43, 44)),
    "r50": ("DeepLabV3+ ResNet-50", "configs/train/final_r50.yaml", "final_r50", (42, 43, 44)),
    "b1": ("LR-ASPP MobileNetV3-L", "configs/train/ps_b1_lraspp.yaml", "ps_b1_lraspp", ()),
    "b2": ("SegFormer-B0", "configs/train/ps_b2_segformer_b0.yaml", "ps_b2_segformer_b0", ()),
    "b3": ("U-Net ResNet-18", "configs/train/ps_b3_unet_r18.yaml", "ps_b3_unet_r18", ()),
    "b4": ("DeepLabV3+ MobileNetV2", "configs/train/ps_b4_dlv3p_mnv2.yaml", "ps_b4_dlv3p_mnv2", ()),
    "b5": ("PV-MambaSeg", "configs/train/ps_b5_pvmambaseg.yaml", "ps_b5_pvmambaseg", ()),
    # trained the PV-S3 way (Phase 3); the e7 / g2_pvs3 seeds listed exist already
    "e6_pvs3": ("final_e6 network, PV-S3 way", "configs/train/e7_pvs3_protocol.yaml", "e7_pvs3_protocol", (42,)),
    "g2_pvs3": ("G2 network, PV-S3 way", "configs/train/g2_pvs3_protocol.yaml", "g2_pvs3_protocol", (42, 43, 44)),
}
for _b in ("b1", "b2", "b3", "b4"):
    MODELS[f"{_b}_pvs3"] = (MODELS[_b][0] + ", PV-S3 way", MODELS[_b][1].replace(".yaml", "_pvs3.yaml"), MODELS[_b][2] + "_pvs3", ())
for _k in ("g2", "e6", "r50", "b1", "b2", "b3", "b4"):  # Phase 4, CSB
    MODELS[f"csb_{_k}"] = (MODELS[_k][0], f"configs/train/ps_csb_{_k}.yaml", f"ps_csb_{_k}", ())


def run_name(key, seed):
    base = MODELS[key][2]
    return base if seed == 42 else f"{base}_s{seed}"


def checkpoint(key, seed):
    root = OLD_CK if seed in MODELS[key][3] else os.path.join(PS, "checkpoints")
    return os.path.join(root, run_name(key, seed), "last.pt")


def overrides(key, seed):
    """--set overrides to train (or rebuild the config of) one seed of a model."""
    return [f"seed={seed}", f"run_name={run_name(key, seed)}"] + ([] if seed in MODELS[key][3] else PS_PATHS)
