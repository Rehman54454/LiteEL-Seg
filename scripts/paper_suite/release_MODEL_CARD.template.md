# Model card: LiteEL-Seg G2

## Model details
- **Architecture:**
  - encoder: MobileNetV3-Large (ImageNet-pretrained, timm `mobilenetv3_large_100`) at output stride 16, last stage dilated;
  - context module: LightASPP (1×1 conv, depthwise-separable 3×3 at rates 6/12/18, image pooling; 64 channels per branch → 128);
  - decoder: lightweight, three fusion stages with depthwise-separable refinement;
  - segmentation head: 5 classes.
- **Size:** 3.43 M parameters, 3.85 GFLOPs at 448 × 448 (2 × MACs counted with thop).
- **Training recipe:**
  - data: the full official UCF-EL training split (8,587 cells), short side 448, multi-scale 0.6–1.5, 416 crops;
  - loss: cross-entropy with inverse-sqrt class weights (capped at 3× / 10× background) + Dice + background OHEM;
  - optimisation: AdamW, 100 epochs, EMA weights of the final epoch.
- **Inference:** short side 448, argmax.

## Intended use
- **Intended for:** pixel-level localisation of cracks, contact (finger) defects, interconnect defects and corrosion in cell-level EL images of crystalline-silicon PV modules, as decision support in inspection.
- **Not intended for:** unsupervised acceptance or rejection decisions, or EL images with a very different cell technology or resolution, unless the model has been validated on them.

## Evaluation
- **UCF-EL official test split** (2,289 cells; background counted; mean IoU of the 4 defect classes; 5 training seeds):
  - mIoU_4 = **{{G2}}**;
  - per-class IoU: {{G2_CLASSES}}.
- **Further results:** the statistical comparison with DeepLabV3+-R50 and the lightweight baselines, the second dataset (CSB) and the PV-S3-protocol numbers are in the paper tables (`outputs/paper_suite/tables/`).

## Limitations
- **Interconnect** is the weakest and least stable class (low recall, large seed-to-seed variance). This is partly due to partial annotation of busbar segments.
- **Small-spot corrosion** on modules not seen in training is often missed.
- **Seeds and splits:** results come from 5 seeds on one official test split, and the UCF-EL test split shares modules with the training split.
- **Other EL data** (other sources, cameras or cell types) may need fine-tuning. On CSB the model was retrained, not transferred.

## Ethical and practical considerations
- **Missed defects:** a false negative can leave a degraded module in service, so predictions should be reviewed by an inspector.
- **Training data:** the model was trained on the publicly available UCF-EL dataset only.
