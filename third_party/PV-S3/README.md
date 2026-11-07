# PV-S3 (third-party code, NOT included)

- **Upstream:** https://github.com/abj247/PV-S3, branch `main`. A snapshot of the branch was downloaded as a zip (repository last
  pushed 2025-09-26); no commit hash was recorded with the snapshot.
- **Licence / citation:** see the upstream repository; cite the PV-S3 paper (see the main README).
- This folder contains only what is needed to repeat our faithfulness run: the exact command, our one-line change as a patch, and
  the file:line references for the background exclusion. No PV-S3 code is redistributed here.

## Faithfulness run (paper Table 2, "Official PV-S3 code, all labels, unsup. weight 0")

1. Clone upstream into `third_party/PV-S3/upstream/` (or set `PVS3_ROOT`).
2. Create the separate conda env `pvs3` (python 3.10, torch 2.7.1+cu128, numpy 1.23.5, opencv 4.8.1.78, scikit-learn 1.3.2,
   torchmetrics 1.2.1, wandb, seaborn, matplotlib 3.7.5). Never run it in the main env.
3. Build the workspace (copies their code, our split lists, the UCF-EL images; UCF ignore value 128 -> 0 in the mask copies):
   `python scripts/paper_suite/pvs3_official_prepare.py` (uses `DATA_ROOT`, `PVS3_ROOT`, `PVS3_WORKSPACE`).
4. Download their ResNet-50 backbone from the Drive link in their README to
   `$PVS3_WORKSPACE/VocCode/Model/Deeplabv3_plus/Backbones/pretrained/resnet50.pth`.
5. Apply our one-line change inside the workspace copy: `git apply --directory=PV-S3 third_party/PV-S3/pin_memory.patch`
   (run from `$PVS3_WORKSPACE`; or edit the line by hand). It only disables pinned memory: their trainer iterates
   `zip(cycle(self.supervised_loader), ...)` (`main/train.py:202`), `itertools.cycle` keeps every batch of the first pass, and with
   `pin_memory=True` this exhausted the Windows pinned-memory limit at iteration 360 of epoch 1. Pinning changes only the copy
   speed, not the values (pre-registration amendment A7).
6. Run `powershell scripts/paper_suite/pvs3_official_run.ps1` (or the command below from the workspace folder).

Exact command (`command.txt`; environment `PYTHONCASEOK=1`, `WANDB_MODE=offline`):

```
python PV-S3/main/main.py -g 1 --batch_size 16 --epochs 30 --labeled_examples 8931 -lr 0.01 --unsup_weight 0
```

Result: `results/pvs3_official/final_evaluation.txt` (Class_IoU 1-4 = 94.40 / 81.64 / 52.83 / 94.65, mean 80.88). Their logged
`Mean_IoU` averages 5 bins including the always-zero background bin, so the 4-class mean is computed from `Class_IoU`.

## Background is excluded from loss and metric (ignore_index 0)

| File:line (upstream) | Code |
|---|---|
| `main/configs/config_deeplab_v3+.json:7` | `"ignore_index": 0,` |
| `main/Dataloader/pvs3.py:68` | `kwargs['ignore_index'] = 0` |
| `main/main.py:89` | `ignore_index=0)` |
| `main/train.py:30` | `self.ignore_index = 0` |
| `main/Model/Deeplabv3_plus/EntireModel.py:51` | `loss = F.cross_entropy(output_l, y, ignore_index=self.ignore_index)` |
| `main/Model/Deeplabv3_plus/EntireModel.py:63` | `loss_sup = F.cross_entropy(output_l, target_l, ignore_index=self.ignore_index)` |
| `main/Utils/metrics.py:58-62` | `_, predict = torch.max(output, 1) ⏎ predict = predict + 1 ⏎ target = target + 1 ⏎ predict = predict * (target > 0).long()` |
| `main/Utils/metrics.py:75-76` | `if ignore_index is not None: ⏎ target[target == ignore_index] = -1` |

`metrics.py:58-62` shifts prediction and target by +1 and multiplies the prediction by `(target > 0)`, so pixels whose label is
the ignore value never count; with `ignore_index = 0` (`configs/config_deeplab_v3+.json:7`, `pvs3.py:68`, `main.py:89`,
`train.py:30`) the background class is removed from both the cross-entropy (`EntireModel.py:51,63`) and the IoU.
