"""Phase 2: train one model on one setting and score it on validation.

Training rules, fixed before any run:
  - AdamW, cosine learning-rate decay over MAX_EPOCHS, batch 256;
  - early stopping on the stop trials (last 10% of training, see dl_data.py):
    stop after PATIENCE epochs without a better balanced accuracy there, and
    keep the weights of the best stop-set epoch;
  - the validation score reported is the one of those kept weights;
  - augmentation, if switched on, works inside one trial and needs no labels:
    time shift (+-40 ms), Gaussian noise, channel dropout, amplitude scaling.

BatchNorm runs in evaluation mode when scoring. The test set is not in the cache.
"""

import copy
import time

import numpy as np
import torch
from torch import nn

from dl_models import build, n_params

MAX_EPOCHS = 60
PATIENCE = 10
BATCH = 256
SHIFT = 5          # samples, 40 ms at 128 Hz


def bal_acc(y, pred, n_classes):
    hit = np.bincount(y[pred == y], minlength=n_classes)
    return float((hit / np.maximum(np.bincount(y, minlength=n_classes), 1)).mean())


def augment(x, aug, gen):
    if not any(aug.values()):
        return x
    B, C, T = x.shape
    if aug.get("shift"):
        s = int(torch.randint(-SHIFT, SHIFT + 1, (1,), generator=gen))
        x = torch.roll(x, s, dims=2)
        if s > 0:
            x[:, :, :s] = 0
        elif s < 0:
            x[:, :, s:] = 0
    if aug.get("noise"):
        x = x + 0.1 * torch.randn(x.shape, generator=gen)
    if aug.get("chdrop"):
        x = x * (torch.rand(B, C, 1, generator=gen) > 0.1).float()
    if aug.get("scale"):
        x = x * (0.9 + 0.2 * torch.rand(B, 1, 1, generator=gen))
    return x


@torch.no_grad()
def predict_proba(model, X, batch=1024):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(X[i:i + batch])), 1) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


class Interrupted(Exception):
    """Raised when the run reaches its deadline; its checkpoint is on disk."""


def train(cfg, data, report=None, ckpt_path=None, deadline=None):
    """cfg: model, params, lr, wd, aug, seed. data: X_fit, y_fit, X_stop, y_stop, X_val, y_val.

    report(epoch, val_bal_acc) is called after every epoch and may raise to prune.
    With ckpt_path, the state is saved after every epoch and a later call resumes
    from it. With deadline (a time.time() value), the run saves and raises
    Interrupted once an epoch ends after the deadline.
    Returns (result dict, validation probabilities, best state dict).
    """
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    Xf, yf = data["X_fit"], data["y_fit"]
    n_classes = int(cfg.get("n_classes", 10))
    max_epochs = int(cfg.get("max_epochs", MAX_EPOCHS))
    model = build(cfg["model"], Xf.shape[1], Xf.shape[2], n_classes, **cfg.get("params", {}))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(Xf), torch.from_numpy(yf)

    st = {"best": -1.0, "best_state": None, "best_epoch": -1, "best_val": None, "best_pv": None,
          "wait": 0, "history": [], "epoch": 0, "seconds": 0.0}
    if ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)      # this run's own resume checkpoint (optimizer state included)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
        st = ck["st"]
    t0 = time.time() - st["seconds"]
    for epoch in range(st["epoch"], max_epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=gen)
        total = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            xb = augment(Xt[b].clone(), cfg.get("aug", {}), gen)
            loss = loss_fn(model(xb), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        stop_score = bal_acc(data["y_stop"], predict_proba(model, data["X_stop"]).argmax(1), n_classes)
        pv = predict_proba(model, data["X_val"])
        val_score = bal_acc(data["y_val"], pv.argmax(1), n_classes)
        st["history"].append({"epoch": epoch + 1, "train_loss": round(total / len(yt), 5),
                              "stop_bal_acc": round(stop_score, 5), "val_bal_acc": round(val_score, 5)})
        if stop_score > st["best"]:
            st.update(best=stop_score, best_epoch=epoch + 1, wait=0, best_state=copy.deepcopy(model.state_dict()),
                      best_val=val_score, best_pv=pv)
        else:
            st["wait"] += 1
        st["epoch"], st["seconds"] = epoch + 1, time.time() - t0
        if report is not None:
            report(epoch + 1, val_score)
        if st["wait"] >= PATIENCE:
            break
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "st": st}, tmp)
            tmp.replace(ckpt_path)
        if deadline is not None and time.time() > deadline and epoch + 1 < max_epochs:
            raise Interrupted()

    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()
    yv, pv = data["y_val"], st["best_pv"]
    result = {"cfg": cfg, "n_params": n_params(model), "epochs_run": len(st["history"]),
              "best_epoch": st["best_epoch"], "stop_bal_acc": st["best"], "val_bal_acc": st["best_val"],
              "val_acc": float((pv.argmax(1) == yv).mean()),
              "seconds": round(time.time() - t0, 1), "history": st["history"],
              "n": {"fit": int(len(yf)), "stop": int(len(data["y_stop"])), "val": int(len(yv))}}
    return result, pv, st["best_state"]
