"""Training loop with AMP, EMA, warm-up+cosine LR, smoothed-metric early stopping, rotating checkpoints
and exact resume."""
import csv
import os
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from src.data.dataset import build_dataset, build_loader
from src.engine.checkpoint import (atomic_save, average_ema_checkpoints, latest_checkpoint, load_checkpoint,
                                   rng_state, rotate, set_rng_state)
from src.engine.ema import ModelEMA
from src.engine.evaluator import AMP_DTYPES, evaluate, final_test, load_ema_model, split_eval
from src.engine.scheduler import warmup_cosine, warmup_poly
from src.losses.class_weights import compute_class_weights
from src.losses.combined import CombinedLoss
from src.losses.kd import pixel_kd
from src.metrics.segmentation_metrics import format_metrics
from src.models.factory import build_model
from src.utils.config import load_train_config
from src.utils.logger import abspath, get_logger
from src.utils.seed import set_seed

LOSS_TERMS = ["ce", "dice", "focal", "skeleton_recall", "boundary", "deep_supervision", "bg_ohem", "lovasz", "kd"]


def param_groups(model, lr, weight_decay, encoder_lr_mult):
    """AdamW groups: no weight decay on norm/bias (1-D) params; optional lower LR for the encoder."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        enc = n.startswith("encoder.")
        nd = p.ndim <= 1
        key = (enc, nd)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr * (encoder_lr_mult if enc else 1.0),
                           "weight_decay": 0.0 if nd else weight_decay, "name": f"{'enc' if enc else 'dec'}_{'nd' if nd else 'wd'}"}
        groups[key]["params"].append(p)
    return list(groups.values())


class Trainer:
    def __init__(self, cfg: dict, resume: bool = False, stop_after: int = None, run_test: bool = True):
        self.cfg, self.resume, self.stop_after, self.run_test = cfg, resume, stop_after, run_test
        t = cfg["train"]
        self.run = cfg["run_name"]
        self.ckpt_dir = os.path.join(abspath(cfg["paths"]["checkpoints_dir"]), self.run)
        self.log_dir = os.path.join(abspath(cfg["paths"]["logs_dir"]), self.run)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        self.log = get_logger(f"train_{self.run}", self.log_dir)
        set_seed(cfg["seed"], t["deterministic"])
        if not torch.cuda.is_available():
            raise SystemExit("CUDA not available")
        self.amp_dtype = AMP_DTYPES[t["amp_dtype"]]
        d = cfg["data"]
        self.k, self.ign, self.names = d["num_classes"], d["ignore_index"], d["class_names"]
        self.ignore_background = bool(cfg["loss"].get("ignore_background", False))
        mc = cfg["eval"].get("monitor_classes")
        self.monitor_name = "mIoU(" + ",".join(self.names[c][:5] for c in mc) + ")" if mc else "mIoU_4"

        # data
        lw = cfg["loss"]["weights"]
        skel = {"enabled": lw.get("skeleton_recall", 0) > 0, **cfg["loss"].get("skeleton", {})}
        full = build_dataset(cfg, "train")
        idx = None
        if t.get("subset"):
            idx = np.sort(np.random.default_rng(cfg["seed"]).choice(len(full), int(t["subset"]), replace=False))
        self.train_ds = build_dataset(cfg, "train", indices=idx, copy_paste=cfg["augment"].get("copy_paste"),
                                      skeleton=skel)
        vidx = None
        if t.get("val_subset"):
            vidx = np.arange(min(int(t["val_subset"]), len(build_dataset(cfg, "val", eval_mode="native"))))
        self.val_ds = build_dataset(cfg, "val", eval_mode=cfg["eval"]["mode"], indices=vidx)
        self.train_dl = build_loader(cfg, self.train_ds, train=True)
        self.val_dl = build_loader(cfg, self.val_ds, train=False, eval_mode=cfg["eval"]["mode"])
        self.iters = len(self.train_dl)

        # model / loss / optim
        self.model = build_model(cfg["model"]).cuda()
        if t.get("init_from"):  # fine-tuning: start from another run's EMA weights (fresh optimizer/schedule/EMA)
            self.model.load_state_dict(torch.load(abspath(t["init_from"]), map_location="cpu",
                                                  weights_only=False)["ema"]["module"])
            self.log.info("initialised from the EMA weights of %s", t["init_from"])
        self.ema = ModelEMA(self.model, t["ema_decay"])
        cw_cfg = cfg["loss"].get("class_weights") or {}
        cw = None
        if cw_cfg.get("mode"):
            cw = compute_class_weights(os.path.join(abspath(cfg["paths"]["splits_dir"]), "train.csv"), self.k,
                                       cw_cfg["mode"], cw_cfg.get("beta", 0.9999999), cw_cfg.get("max_weight", 50.0),
                                       cache_path=abspath(cw_cfg.get("cache_path", "outputs/class_weights.json")),
                                       max_ratio_to_bg=cw_cfg.get("max_ratio_to_bg"))
        self.class_weights = cw
        self.criterion = CombinedLoss(cfg["loss"], self.k, self.ign, cw).cuda()
        # optional knowledge distillation from a frozen teacher (its EMA weights), see src/losses/kd.py
        self.kd, self.teacher = cfg.get("kd") or {}, None
        if self.kd.get("weight"):
            tcfg = load_train_config(self.kd["teacher_config"], ["train.deterministic=false"])
            self.teacher, _ = load_ema_model(tcfg, abspath(self.kd["teacher_ckpt"]))
            for p in self.teacher.parameters():
                p.requires_grad_(False)
            self.log.info("KD teacher %s (%s), T=%s, weight %s", self.kd["teacher_ckpt"], tcfg["model"]["name"],
                          self.kd.get("temperature", 2.0), self.kd["weight"])
        groups = param_groups(self.model, t["lr"], t["weight_decay"], t["encoder_lr_mult"])
        if t.get("optimizer", "adamw") == "sgd":
            self.opt = torch.optim.SGD(groups, lr=t["lr"], momentum=t.get("momentum", 0.9))
        else:
            self.opt = torch.optim.AdamW(groups, lr=t["lr"], betas=(0.9, 0.999))
        sched = warmup_poly if t.get("schedule", "cosine") == "poly" else warmup_cosine
        self.sched = sched(self.opt, t["max_epochs"] * self.iters, int(t["warmup_epochs"] * self.iters),
                           t["min_lr"] / t["lr"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=t["amp_dtype"] == "fp16")

        # state
        self.epoch, self.best, self.es_counter, self.history, self.stopped = 0, float("-inf"), 0, [], False
        self.best_epoch = None
        if resume:
            self._try_resume()
        self.tb = SummaryWriter(os.path.join(self.log_dir, "tb"), purge_step=self.epoch + 1)

    # ------------------------------------------------------------------ checkpoints
    def _state(self) -> dict:
        return {"model": self.model.state_dict(), "ema": self.ema.state_dict(), "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(), "scaler": self.scaler.state_dict(), "epoch": self.epoch,
                "best_metric": self.best, "best_epoch": self.best_epoch, "es_counter": self.es_counter,
                "metric_history": list(self.history), "stopped": self.stopped, "rng": rng_state(),
                "config": self.cfg, "class_weights": self.class_weights}

    def _try_resume(self):
        path = latest_checkpoint(self.ckpt_dir)
        if path is None:
            self.log.info("--resume: no checkpoint in %s, starting fresh", self.ckpt_dir)
            return
        ck = load_checkpoint(path)
        self.model.load_state_dict(ck["model"])
        self.ema.load_state_dict(ck["ema"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.best, self.best_epoch = ck["epoch"], ck["best_metric"], ck.get("best_epoch")
        self.es_counter, self.history, self.stopped = ck["es_counter"], list(ck["metric_history"]), ck["stopped"]
        set_rng_state(ck["rng"])
        self._truncate_csv(self.epoch)
        self.log.info("RESUMED from %s | completed epoch %d -> next epoch %d | lr %.6e | best smoothed %.4f "
                      "(epoch %s) | es_counter %d | history %s | stopped %s",
                      os.path.basename(path), self.epoch, self.epoch + 1, self.opt.param_groups[0]["lr"],
                      self.best, self.best_epoch, self.es_counter, [round(h, 4) for h in self.history], self.stopped)

    def _truncate_csv(self, last_epoch):
        path = os.path.join(self.log_dir, "metrics.csv")
        if not os.path.exists(path):
            return
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return
        fields = list(rows[0].keys())
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows([r for r in rows if int(r["epoch"]) <= last_epoch])

    # ------------------------------------------------------------------ loop
    def train_one_epoch(self):
        self.model.train()
        self.train_dl.sampler.set_epoch(self.epoch)
        t = self.cfg["train"]
        sums = {k: torch.zeros((), device="cuda") for k in LOSS_TERMS + ["total"]}
        n, data_time = 0, 0.0
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        t_wait = time.perf_counter()
        for batch in self.train_dl:
            data_time += time.perf_counter() - t_wait
            x = batch[0].cuda(non_blocking=True)
            y = batch[1].cuda(non_blocking=True)
            if self.ignore_background:  # PV-S3 setup: CE with ignore_index=0, background never supervised
                y = y.masked_fill(y == 0, self.ign)
            extras = {k: v.cuda(non_blocking=True) for k, v in batch[2].items()} if len(batch) > 2 else None
            with torch.autocast("cuda", dtype=self.amp_dtype or torch.float32, enabled=self.amp_dtype is not None):
                out = self.model(x)
            loss, terms = self.criterion(out, y, extras)
            if self.teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_logits = self.teacher(x)["seg"]
                kd = pixel_kd(out["seg"], t_logits, y, self.kd.get("temperature", 2.0), self.ign)
                loss = loss + float(self.kd["weight"]) * kd
                terms["kd"] = kd.detach()
            self.opt.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            if t["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t["grad_clip"])
            self.scaler.step(self.opt)
            self.scaler.update()
            self.sched.step()
            self.ema.update(self.model)
            sums["total"] += loss.detach()
            for k, v in terms.items():
                sums[k] += v
            n += 1
            t_wait = time.perf_counter()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        avg = {k: (v / max(n, 1)).item() for k, v in sums.items()}
        if not np.isfinite(avg["total"]):
            raise FloatingPointError(f"non-finite training loss at epoch {self.epoch}")
        avg.update(train_time=dt, data_wait=data_time, iters=n,
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 1024**3)
        return avg

    def validate(self):
        t0 = time.perf_counter()
        res = evaluate(self.ema.module, self.val_dl, self.k, self.ign, self.amp_dtype, self.cfg["eval"]["tta_flip"],
                       bg_threshold=self.cfg["eval"].get("bg_threshold"),
                       infer_short=self.cfg["eval"].get("infer_short"),
                       logit_bias=self.cfg["eval"].get("logit_bias"))
        res["val_time"] = time.perf_counter() - t0
        return res

    def _write_csv(self, row: dict):
        path = os.path.join(self.log_dir, "metrics.csv")
        new = not os.path.exists(path)
        if not new:  # columns changed (e.g. resumed with a newer trainer): rewrite with the union header
            with open(path, newline="") as f:
                old = list(csv.DictReader(f))
            fields = list(old[0].keys()) if old else []
            if fields and set(fields) != set(row):
                fields += [k for k in row if k not in fields]
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(old + [row])
                return
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)

    def fit(self):
        t = self.cfg["train"]
        es, window = self.cfg["early_stopping"], self.cfg["eval"]["smooth_window"]
        self.log.info("run %s | train %d imgs (%d it/epoch, bs %d) | val %d imgs (%s) | amp %s | class weights %s",
                      self.run, len(self.train_ds), self.iters, t["batch_size"], len(self.val_ds),
                      self.cfg["eval"]["mode"], t["amp_dtype"],
                      [round(w, 3) for w in self.class_weights] if self.class_weights else None)
        ran = 0
        while not self.stopped and self.epoch < t["max_epochs"]:
            self.epoch += 1
            lr = self.opt.param_groups[0]["lr"]
            tr = self.train_one_epoch()
            va = self.validate()
            # monitored metric: mIoU_4 by default, or the mean IoU of eval.monitor_classes (e.g. [1, 2, 3])
            # under eval.protocol=pvs3 the IoUs are the PV-S3 ones (background excluded)
            mc = self.cfg["eval"].get("monitor_classes")
            mon = va["pvs3"] if self.cfg["eval"].get("protocol", "ours") == "pvs3" else va
            raw = float(np.nanmean(mon["iou"][list(mc)])) if mc else mon["mIoU_4"]
            self.history.append(raw)
            smoothed = float(np.mean(self.history[-window:]))
            improved = smoothed > self.best + es["min_delta"]
            if improved:
                self.best, self.best_epoch, self.es_counter = smoothed, self.epoch, 0
            else:
                self.es_counter += 1
            if self.es_counter >= es["patience"]:
                self.stopped = True
            state = self._state()
            if improved:
                atomic_save(state, os.path.join(self.ckpt_dir, "best.pt"))
            atomic_save(state, os.path.join(self.ckpt_dir, f"epoch_{self.epoch:04d}.pt"))
            if t.get("save_last"):
                atomic_save(state, os.path.join(self.ckpt_dir, "last.pt"))
            rotate(self.ckpt_dir, t["keep_last"])

            row = {"epoch": self.epoch, "lr": lr, "train_loss": tr["total"],
                   **{f"loss_{k}": tr[k] for k in LOSS_TERMS},
                   "val_mIoU_4": va["mIoU_4"], "val_pvs3_mIoU_4": va["pvs3"]["mIoU_4"],
                   "val_monitor": raw, "val_monitor_smoothed": smoothed,
                   "val_mIoU_5": va["mIoU_5"],
                   **{f"val_iou_{n}": float(v) for n, v in zip(self.names, va["iou"])},
                   "best_smoothed": self.best, "best_epoch": self.best_epoch, "es_counter": self.es_counter,
                   "epoch_time": tr["train_time"] + va["val_time"], "train_time": tr["train_time"],
                   "data_wait": tr["data_wait"], "val_time": va["val_time"], "peak_mem_gb": tr["peak_mem_gb"]}
            self._write_csv(row)
            for k, v in row.items():
                if k != "epoch" and v is not None:
                    self.tb.add_scalar(k, v, self.epoch)
            self.tb.flush()
            iou = " ".join(f"{n[:5]} {100 * v:5.2f}" for n, v in zip(self.names, va["iou"]))
            self.log.info("ep %3d/%d | lr %.2e | loss %.4f | val mIoU_4 %5.2f | %s %5.2f (sm %5.2f, best %5.2f@%s)"
                          " mIoU_5 %5.2f | %s | es %d/%d | %.0fs (train %.0fs, data-wait %.0fs, val %.0fs) | mem %.2fGB%s",
                          self.epoch, t["max_epochs"], lr, tr["total"], 100 * va["mIoU_4"], self.monitor_name,
                          100 * raw, 100 * smoothed, 100 * self.best,
                          self.best_epoch, 100 * va["mIoU_5"], iou, self.es_counter, es["patience"],
                          row["epoch_time"], tr["train_time"], tr["data_wait"], va["val_time"], tr["peak_mem_gb"],
                          " *best*" if improved else "")
            ran += 1
            if self.stopped:
                self.log.info("early stopping: smoothed val %s did not improve for %d epochs", self.monitor_name,
                              es["patience"])
            if self.stop_after and ran >= self.stop_after and not self.stopped and self.epoch < t["max_epochs"]:
                self.log.info("--stop-after %d reached; exiting (resume with --resume)", self.stop_after)
                return None
        self.tb.close()
        if not self.run_test:
            return None
        ev, out = self.cfg["eval"], None
        best = os.path.join(self.ckpt_dir, "best.pt")
        if ev.get("test_best", True) and os.path.exists(best):
            self.log.info("final evaluation: best.pt (epoch %s, smoothed val %s %.4f) on TEST", self.best_epoch,
                          self.monitor_name, self.best)
            out = final_test(self.cfg, best, os.path.join(self.log_dir, "test_results.json"), self.log.info)
        last = os.path.join(self.ckpt_dir, "last.pt")
        if ev.get("test_last") and os.path.exists(last):
            self.log.info("final evaluation: last.pt (epoch %d) on TEST", self.epoch)
            out = final_test(self.cfg, last, os.path.join(self.log_dir, "test_results_last.json"), self.log.info)
            for split in ev.get("extra_splits") or []:  # e.g. the held-out training modules (corrosion check)
                split_eval(self.cfg, last, split, os.path.join(self.log_dir, f"{split}_results_last.json"),
                           self.log.info)
        n_avg = int(ev.get("test_avg_last") or 0)
        if n_avg > 1:  # uniform average of the EMA weights of the last n epoch checkpoints (needs keep_last >= n)
            path, epochs = average_ema_checkpoints(self.ckpt_dir, n_avg,
                                                   os.path.join(self.ckpt_dir, f"avg_last{n_avg}.pt"))
            self.log.info("final evaluation: EMA weights averaged over epochs %s on TEST", epochs)
            final_test(self.cfg, path, os.path.join(self.log_dir, f"test_results_avg{n_avg}.json"), self.log.info)
        return out
