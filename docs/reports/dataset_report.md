# UCF-EL-Defect Dataset Inspection Report

- **Dataset path:** `Dataset/UCF-EL-Defect-main/`
- **Inspected:** 2026-10-24
- **Mode:** read-only. Nothing in `Dataset/` was modified, moved or deleted. The analysis scripts ran from a temporary folder, using the `c2f-seg` conda env with `python -I`.

---

## 1. Git LFS check

`.gitattributes` contains a single rule: `*.pth filter=lfs diff=lfs merge=lfs -text`. Only the model weights were stored in LFS. The images are not LFS files.

I scanned all 74,910 files by reading their first bytes:

| Category | LFS pointers | Real files |
|---|---|---|
| Images (.jpg/.png): Test_Images, training/data, visuals | **0** | 57,830 (all have valid JPEG/PNG magic bytes) |
| defect_percentages/*.json | 0 | 17,064 |
| CSVs, .py, PDF, README | 0 | all |
| `models/model_97.pth` | **1** | 0 |

The only pointer file is `models/model_97.pth`. It is 134 bytes and contains:

```
version https://git-lfs.github.com/spec/v1
oid sha256:7b622a54a60e0ea755a3f454c8f55dab2624cc175b590e2b7228224cb9774902
size 336424708
```

The real weights file is about 336 MB.

Sample file sizes (bytes):

| File | Size |
|---|---|
| Test_Images/M0644C048000.jpg | 13,085 |
| Test_Images/M0750C038100.jpg | 16,022 |
| training/data/train/images/M0768C050100.jpg | 16,228 |
| training/data/train/annotations/Annotated_M9010C057101.png | 1,128 |
| training/data/train/annotations/Annotated_M0489C016100.png | 273 |
| visuals/14118.png | 47,968 |
| models/model_97.pth | **134** (pointer) |

The mask PNGs are small, roughly 0.3–1.3 KB. That is normal for single-channel label maps that are mostly zeros, and they decode correctly.

---

## 2. Folder tree (3 levels)

```
UCF-EL-Defect-main/                         ~1.47 GB total
├── .gitattributes, .gitignore, README.md, requirements.txt
├── AnnotationsCombined.csv                  14.9 MB
├── EL Image Classification Guide Instructions.pdf   0.2 MB
├── ELDefectSegmentation.py, cell_cropping.py
├── Test_Images/                             17,064 files | 333.9 MB | .jpg 16,808, .png 256
├── defect_percentages/                      17,064 files |   1.3 MB | .json (model output per cell)
├── visuals/                                 17,064 files | 862.9 MB | .png (640x480 RGBA prediction plots)
├── models/                                  1 file       | 134 B    | model_97.pth (LFS POINTER)
└── training/                                7 files      |   0.6 MB | .py 5, .csv 2
    └── data/
        ├── train/
        │   ├── images/                      9,562 files  | 204.5 MB | .jpg 9,315, .png 247
        │   └── annotations/                 9,562 files  |   5.9 MB | .png
        └── test/
            ├── images/                      2,289 files  |  46.2 MB | .jpg 2,289
            └── annotations/                 2,289 files  |   1.4 MB | .png
```

`visuals/` and `defect_percentages/` are outputs from running the authors' pretrained model. They are not training data.

---

## 3. Images

- **Unique source images:** 17,064 cell images in `Test_Images/` (16,808 .jpg + 256 .png).
- `training/data/{train,test}/images` holds 11,851 copies of a subset of these. I checked 50 of them and all 50 are byte-identical to the `Test_Images/` file.
- **Formats:**
  - JPGs are 3-channel RGB, but R=G=B, so they are grayscale stored as RGB.
  - PNGs (the `M90xx...` module series) are 1-channel `L`.
- **Resolution varies:**
  - There are 491 distinct sizes. Most are around 290–300 px square; the most common is 296×295.
  - The `M90xx` PNGs are 600×600.
  - Some cells are around 200×200 or 251×252, and the "Bent Cure" series is about 405×406.
  - Images are **not** resized to a common size on disk.

Five sample images:

| File | Mode | W×H | Channels | dtype | min | max |
|---|---|---|---|---|---|---|
| M0172C049010.jpg | RGB (R=G=B) | 312×315 | 3 | uint8 | 48 | 210 |
| M0595C044100.jpg | RGB (R=G=B) | 303×299 | 3 | uint8 | 63 | 147 |
| M0838C028000.jpg | RGB (R=G=B) | 196×200 | 3 | uint8 | 11 | 114 |
| M0313C010000.jpg | RGB (R=G=B) | 285×290 | 3 | uint8 | 10 | 125 |
| M9009C047001.png | L | 600×600 | 1 | uint8 | 0 | 255 |

Many JPGs use only a narrow intensity range (for example 63–147), so per-image normalization or contrast stretching may help.

---

## 4. Masks: **YES, ready-made masks exist**

- **Location:**
  - `training/data/train/annotations/`: 9,562 PNGs
  - `training/data/test/annotations/`: 2,289 PNGs
- **Naming:** `Annotated_<image stem>.png`
- **Format:** single-channel `L`, uint8, no palette.
- **Resolution:** each mask is exactly the same size as its image (0 mismatches in 600 sampled pairs). Sizes vary the same way the images do.
- **Unique pixel values:** `{0, 1, 2, 3, 4, 128}`.

I worked out the class mapping by rasterizing the CSV regions and comparing them with the masks. There was 99.8% pixel agreement on 400 images, and the per-region majority value was checked for every region:

| Mask value | Class | CSV `Defect_Class` values mapped to it |
|---|---|---|
| 0 | background / no defect | – |
| 1 | **Crack** | Crack_Closed, Crack_Isolated, Crack_Resistive |
| 2 | **Contact** | Contact_FrontGridInterruption, Contact_NearSolderPad |
| 3 | **Interconnect** | Interconnect_HighlyResistive *only* |
| 4 | **Corrosion** | Contact_Corrosion |
| 128 | **ignore** (`ignore_index=128` in train.py) | Interconnect_BrightSpot, Interconnect_Disconnected, Contact_BeltMarks, Unknown |

Pixel distribution:

| Value | Train pixels (%) | Train images containing | Test pixels (%) | Test images containing |
|---|---|---|---|---|
| 0 background | 87.81 | 9,562 | 91.94 | 2,289 |
| 1 crack | 5.30 | 3,788 | 5.61 | 918 |
| 2 contact | 1.96 | 8,052 | 2.14 | 1,984 |
| 3 interconnect | **0.089** | 203 | 0.110 | 44 |
| 4 corrosion | **0.050** | 55 | 0.047 | 12 |
| 128 ignore | 4.79 | 518 | 0.15 | 55 |

Notes:

- **Class imbalance is severe.** Interconnect and corrosion each make up less than 0.1% of pixels. Corrosion appears in only 55 train images and 12 test images.
- **The 600×600 `M90xx` images are a special case.**
  - There are 247 of them in train and none in test.
  - 225 of them are labelled Interconnect_Disconnected, so their masks are about 99% value 128.
  - They contribute almost no supervised pixels.

---

## 5. AnnotationsCombined.csv

- **Rows:** 89,087, covering 16,941 unique filenames.
- **Columns:** `filename, file_size, file_attributes, region_count, region_id, region_shape_attributes, region_attributes`

**Format:** a VGG Image Annotator (VIA) CSV export.

- Each row is one region, so there are `region_count` rows per image.
- `region_shape_attributes` is a JSON string describing the shape.
- `region_attributes` is a JSON string of the form `{"Defect_Class": ...}`.
- Images with no defects have one row with `region_count=0` and empty `{}` attributes. There are 5,086 such files.

Shape types:

| Shape | Count | JSON fields |
|---|---|---|
| rect (bounding box) | 59,046 | x, y, width, height |
| polygon | 24,811 | all_points_x, all_points_y |
| none (empty, no-defect rows) | 5,103 | – |
| circle | 79 | cx, cy, r |
| ellipse | 48 | cx, cy, rx, ry, theta |

There is no run-length encoding. Contact defects are mostly rectangles, and cracks are mostly polygons.

First 10 rows (shapes shortened):

| # | filename | rc | id | shape | Defect_Class |
|---|---|---|---|---|---|
| 0 | Bent Cure 0Pa TestName_20201222_165250.586_C001.jpg | 7 | 0 | rect x120 y201 w6 h17 | Contact_NearSolderPad |
| 1 | …C001.jpg | 7 | 1 | rect x297 y201 w3 h25 | Contact_NearSolderPad |
| 2 | …C001.jpg | 7 | 2 | rect x325 y200 w4 h19 | Contact_NearSolderPad |
| 3 | …C001.jpg | 7 | 3 | rect x332 y199 w5 h19 | Contact_NearSolderPad |
| 4 | …C001.jpg | 7 | 4 | rect x288 y296 w4 h20 | Contact_FrontGridInterruption |
| 5 | …C001.jpg | 7 | 5 | rect x30 y296 w4 h45 | Contact_NearSolderPad |
| 6 | …C001.jpg | 7 | 6 | rect x154 y343 w5 h17 | Contact_NearSolderPad |
| 7 | …C002.jpg | 3 | 0 | polygon (10 pts) | Crack_Closed |
| 8 | …C002.jpg | 3 | 1 | polygon (12 pts) | Crack_Isolated |
| 9 | …C002.jpg | 3 | 2 | polygon (5 pts) | Crack_Resistive |

`Defect_Class` counts:

| Class | Regions |
|---|---|
| Contact_FrontGridInterruption | 40,511 |
| Contact_NearSolderPad | 20,359 |
| Crack_Closed | 8,464 |
| Crack_Resistive | 7,968 |
| (empty / no defect) | 5,113 |
| Crack_Isolated | 4,453 |
| Interconnect_HighlyResistive | 895 |
| Interconnect_BrightSpot | 675 |
| Interconnect_Disconnected | 361 |
| Contact_Corrosion | 145 |
| Unknown | 127 |
| Contact_BeltMarks | 16 |

---

## 6. Train/test split files

Both files are in `training/`, with columns `imagename, annotatedname`. The README says they are at the repo root; they are not.

| File | Rows | Duplicates | Images found | Masks found |
|---|---|---|---|---|
| `training/train_images.csv` | 9,562 | 0 | 9,562 / 9,562 | 9,562 / 9,562 |
| `training/test_images.csv` | 2,289 | 0 | 2,289 / 2,289 | 2,289 / 2,289 |

There is no overlap between train and test. No `val_images.csv` exists, but `dataloader.py` references one for `set='val'`. `train.py` only uses `train` and `test`.

First 5 rows of `train_images.csv`:

```
imagename,annotatedname
Bent Cure 0Pa TestName_20201222_165250.586_C001.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C001.png
Bent Cure 0Pa TestName_20201222_165250.586_C002.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C002.png
Bent Cure 0Pa TestName_20201222_165250.586_C003.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C003.png
Bent Cure 0Pa TestName_20201222_165250.586_C004.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C004.png
Bent Cure 0Pa TestName_20201222_165250.586_C005.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C005.png
```

First 5 rows of `test_images.csv`:

```
imagename,annotatedname
Bent Cure 0Pa TestName_20201222_165250.586_C014.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C014.png
Bent Cure 0Pa TestName_20201222_165250.586_C029.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C029.png
Bent Cure 0Pa TestName_20201222_165250.586_C034.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C034.png
Bent Cure 0Pa TestName_20201222_165250.586_C047.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C047.png
Bent Cure 0Pa TestName_20201222_165250.586_C056.jpg,Annotated_Bent Cure 0Pa TestName_20201222_165250.586_C056.png
```

The split contains essentially **only images that have defects**:

- 11,851 split images, compared with 11,855 annotated images that have at least one region.
- All 5,086 defect-free cells are left out of the split.

---

## 7. Code

| File | Purpose |
|---|---|
| `ELDefectSegmentation.py` | Inference and demo only. Loads DeepLabV3-ResNet50 with a 5-class `DeepLabHead`, plus aux loss, from `models/model_97.pth`. Runs over every file in `Test_Images/`. Preprocessing: `ToTensor` then `Normalize(mean=.5, std=.2)`, with no resizing. If an image is wider than 2000 px, it treats it as a full module and crops it into 6×12 cells with `cell_cropping`. **Decoding:** if softmax P(background) ≥ 0.52 the pixel is background; otherwise it gets the argmax over classes 1–4. Writes per-cell defect fractions `{crack, contact, interconnect, corrosion}` to `defect_percentages/`, and plots go to `visuals/`. **This confirms the order 1=crack, 2=contact, 3=interconnect, 4=corrosion.** |
| `cell_cropping.py` | Classical computer vision that splits a whole-module EL image into individual cell images. It blurs, then runs Hough lines to find module edges and corners (or you click the corners manually), applies a perspective warp, and divides the result into a grid. It is not needed, because the dataset is already cropped to cells. |
| `training/train.py` | Training script adapted from the torchvision segmentation reference. Defaults: `deeplabv3_resnet50` pretrained, aux loss, 5 classes, batch 16, 100 epochs, SGD with lr 0.005, momentum 0.9 and wd 1e-4, poly LR schedule. Loss is `cross_entropy(ignore_index=128)` with optional `--class-weights` (sklearn "balanced"). Evaluation uses the same background-threshold decoding with default 0.54, and reports confusion matrix and IoU. Saves `model_{epoch}.pth`, `checkpoint.pth` and `best_model.pth`. Must be run from inside `training/` because of its relative paths. |
| `training/dataloader.py` | `DefectClassificationDataset`. Reads `train_images.csv` or `test_images.csv`, opens the image (`.convert('RGB')`) and the mask from `data/<split>/images/` and `data/<split>/annotations/`. It does not build masks; it loads the pre-made PNGs. |
| `training/presets.py` | **Train:** RandomResize with the shorter side at 177–442 px (base 295, ×0.6–1.5), then H-flip, V-flip and Rot90 (each with p=0.5), RandomCrop 250×250, GaussianBlur (7×7, σ=2) applied to the image only, ToTensor, then ImageNet Normalize. **Eval:** resize the shorter side to 295, then ToTensor and ImageNet Normalize. |
| `training/transforms.py` | Paired image/mask transforms. Masks are resized with NEAREST. `RandomCrop` pads masks with **128** (ignore). |
| `training/utils.py` | Metric logger, confusion matrix and IoU, distributed helpers. `collate_fn` pads masks with **255**, but the loss ignores 128. This mismatch would only matter if a batch held masks of different sizes; train crops are a fixed 250 and eval batch size is 1. |

**No code in the repo creates masks from `AnnotationsCombined.csv`.** The masks were made outside this code, and the mapping in §4 was worked out from the data. Two things in `train.py` may need fixing before it runs as-is:

- `target_names = ['no-defect', 'crack']` has 2 entries but there are 5 classes. This will break `classification_report` when `--visualize` or `--test-only` is used.
- It uses the deprecated `pretrained=` argument of torchvision; newer versions expect `weights=`.

---

## 8. Consistency

| Check | Result |
|---|---|
| Unique filenames in CSV | 16,941 |
| CSV filenames found in `Test_Images/` | **16,941 (0 missing)** |
| `Test_Images/` files with no CSV entry | **123** (e.g. `M0304C016100.jpg`, `M0304C055100.jpg`, … mostly the M0304 module) |
| CSV images with ≥1 defect region | 11,855 |
| CSV images with 0 regions (defect-free) | 5,086 |
| Split images (train+test) found in `Test_Images/` and in the CSV | 11,851 / 11,851 |
| Annotated defect images not in the split | 5 (e.g. `M0488C024100.jpg`, `M0824C010000.jpg`) |
| `Test_Images/` not in any split | 5,213 (the 5,086 defect-free + 123 unannotated + a few others) |
| Split CSV ↔ `training/data` folders | perfect 1:1 match for images and masks, with no extra files |
| Image vs mask dimensions | 0 mismatches (600 sampled) |

---

## 9. Environment

- **`python` on PATH:** not usable. It is only the Microsoft Store alias stub. Use the miniconda environments instead.

| Interpreter | Python | torch | CUDA | numpy | pandas | opencv | Pillow |
|---|---|---|---|---|---|---|---|
| `miniconda3` (base) | 3.14.7 | not installed | – | – | – | – | – |
| `miniconda3/envs/c2f-seg` | 3.10.21 | **2.8.0+cu128** (torchvision 0.23.0) | **available** | 1.22.4 | 2.2.3 | 4.10.0 | 12.3.0 |
| `miniconda3/envs/v2e` | 3.9.25 | 2.8.0+cu128 | available | 1.20.0 | not installed | 4.11.0 | 11.3.0 |

- **GPU:** `torch.cuda.get_device_name(0)` → **NVIDIA GeForce RTX 5060 Ti**
  - 16 GB, driver 616.56
  - torch arch list includes `sm_120`, so this Blackwell GPU is supported.

**Do not** run `pip install -r requirements.txt`. It pins `torch==1.12.0`, `numpy==1.23.1` and so on. Torch 1.12 has no RTX 50-series (sm_120) support, and it would downgrade a working environment.

---

## 10. Ready to train?

**Mostly yes.** The images are real files, the masks already exist, the split files are valid, and the GPU works.

| # | Issue | Severity | Next step |
|---|---|---|---|
| 1 | `models/model_97.pth` is an LFS pointer (134 B instead of 336 MB) | Blocks only using or fine-tuning the authors' pretrained model. **Not** a blocker for training your own model. | Download the real file: `git lfs install; git clone https://github.com/ucf-photovoltaics/UCF-EL-Defect` (or fetch `https://media.githubusercontent.com/media/ucf-photovoltaics/UCF-EL-Defect/main/models/model_97.pth`) and check that its sha256 is `7b622a54…4902`. |
| 2 | No working `python` on PATH, and `requirements.txt` pins torch 1.12, which does not support the RTX 5060 Ti | Blocker for running anything | `conda activate c2f-seg`, or better, create a dedicated env: `conda create -n eldefect python=3.10`, then install torch/torchvision cu128 wheels and `pandas opencv-python pillow scikit-learn matplotlib`. Ignore the old pins. |
| 3 | Masks contain 128 = ignore (4.8% of train pixels; whole-cell for 225 `M90xx` images) | Must be handled | Use `ignore_index=128` in the loss and in metrics. Keep pad/fill values for masks at 128, not 255. |
| 4 | Extreme class imbalance (interconnect 0.09%, corrosion 0.05% of pixels; corrosion in 55 train images) | Hurts quality | Use class-weighted CE and/or Dice/focal loss, oversample images that contain classes 3 and 4, and report per-class IoU. |
| 5 | No validation split; the paper split excludes 5,086 defect-free cells | Design choice | Carve a validation set out of `train_images.csv`, grouped by module ID prefix (e.g. `M0644`) to avoid leakage. Optionally add defect-free cells as all-zero masks. |
| 6 | Variable image sizes (491 distinct sizes) | Minor | Resize or pad to a fixed size, e.g. resize the shorter side to 295 then crop or pad to 256 or 288, using NEAREST for masks. |
| 7 | `train.py` quirks (`target_names` has 2 entries, deprecated `pretrained=`, relative paths) | Only if you reuse their script | Set 5 `target_names`, use `weights=`, and run from `training/`. |

**Recommended next step:** build the dataloader directly on `training/data/{train,test}` using `training/{train,test}_images.csv`. Use 5 classes `[background, crack, contact, interconnect, corrosion]` with `ignore_index=128`. You do not need to generate masks from the CSV.
