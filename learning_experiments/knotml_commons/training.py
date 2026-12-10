"""Training loop, evaluation, logging and diagnostics."""

import math
import sys
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F

from .data import LOG_DIR, save_index


class Logger:
    """prints and writes every line to LOG_DIR/<name>.log. Overwrites an existing log of the same name."""

    def __init__(self, name: str) -> None:
        self.path = LOG_DIR / f"{name}.log"  # name may contain a subfolder, e.g. "checks/alexander"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", encoding="utf-8")  # noqa: SIM115  (stays open for the whole run)
        # a Windows console / redirected stdout may use cp1252, which cannot print e.g. "Δ": replace instead of crashing
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="replace")

    def __call__(self, *parts) -> None:
        line = " ".join(str(part) for part in parts)
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


# ======================================================================================================================
# diagnostics
# ======================================================================================================================


def confusion_matrix(preds: torch.Tensor, targets: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    """[true class, predicted class] counts"""
    return torch.bincount(targets * n_classes + preds, minlength=n_classes**2).view(n_classes, n_classes)


def format_confusion(confusion: torch.Tensor, names: list[str]) -> str:
    """the confusion matrix as text, columns labelled with the last 3 characters of the class name"""
    name_width = max(len(name) for name in names) + 1
    lines = [" " * name_width + "".join(f"{name[-3:]:>6}" for name in names) + "   acc"]
    for i, name in enumerate(names):
        row = confusion[i]
        counts = "".join(f"{count.item():>6}" for count in row)
        lines.append(f"{name:<{name_width}}{counts}  {row[i].item() / row.sum().item():.3f}")
    return "\n".join(lines)


def accuracy_by_save_index(preds: torch.Tensor, y: torch.Tensor, test_idx: torch.Tensor, n_bins: int = 5) -> str:
    """leakage diagnostic: test accuracy by position in the trajectory.

    All trajectories start from the same base conformation. If early saves (close to the start) are much easier
    than late ones, the network partly recognises the start shape instead of the topology.
    """
    saves = save_index(test_idx)
    correct = (preds == y[test_idx]).float()
    bin_edges = torch.linspace(0, int(saves.max()) + 1, n_bins + 1).long().tolist()
    parts = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:], strict=True):
        in_bin = (saves >= lo) & (saves < hi)
        parts.append(f"saves {lo:2d}-{hi - 1:2d}: {correct[in_bin].mean().item() * 100:5.1f}%")
    return " | ".join(parts)


# ======================================================================================================================
# training
# ======================================================================================================================


@torch.no_grad()
def evaluate(model, x, y, idx, prepare_batch, batch_size: int = 256) -> tuple[float, float, torch.Tensor]:
    """-> mean loss, accuracy, predictions on x[idx] (eval mode, bf16 autocast)"""
    model.eval()
    preds, loss_sum = [], 0.0
    for start in range(0, len(idx), batch_size):
        batch = idx[start : start + batch_size]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(prepare_batch(x[batch], False)).float()
        loss_sum += F.cross_entropy(logits, y[batch], reduction="sum").item()
        preds.append(logits.argmax(1))
    preds = torch.cat(preds)
    return loss_sum / len(idx), (preds == y[idx]).float().mean().item(), preds


SCHEDULES = ("constant", "wsd", "decay", "cosine")


def load_checkpoint(path, map_location) -> tuple[dict, dict | None]:
    """-> (model state, optimizer state or None). Checkpoints are dict(model, optimizer, epoch); older ones (before
    stage04) are a bare model state dict, those give no optimizer state."""
    checkpoint = torch.load(path, map_location=map_location)
    if "model" in checkpoint and "optimizer" in checkpoint:
        return checkpoint["model"], checkpoint["optimizer"]
    return checkpoint, None


def lr_schedule(schedule: str, total_steps: int, warmup_steps: int, decay_start: int) -> Callable[[int], float]:
    """-> step -> factor on the base learning rate. Every schedule but decay starts with a linear warmup, then

    constant: constant (no decay at all). Exploration: train until the curve flattens, then branch a cooldown
    wsd:      warmup-stable-decay: constant, then linear decay to 0 from decay_start to the end (logged presets)
    decay:    linear decay from the full rate to 0 over the whole run, no warmup. The cooldown branch of a constant
              run: --init <checkpoint> restores the optimizer state too, so no warmup is needed
    cosine:   cosine decay to 0 over the whole run (what the first experiments used)
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}")

    def factor(step: int) -> float:
        if schedule == "decay":
            return max(0.0, 1 - step / total_steps)
        warmup = min(1.0, (step + 1) / warmup_steps)
        if schedule == "constant":
            return warmup
        if schedule == "cosine":
            return warmup * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total_steps)))
        steps_left = total_steps - step
        return warmup * min(1.0, max(0.0, steps_left / max(1, total_steps - decay_start)))

    return factor


def train_one_epoch(
    model, optimizer, scheduler, x, y, train_idx, prepare_batch, batch_size: int
) -> tuple[float, float]:
    """one pass over the shuffled training set -> (mean loss, accuracy)"""
    model.train()
    order = train_idx[torch.randperm(len(train_idx), device=x.device)]
    loss_sum, n_correct = 0.0, 0
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        inputs = prepare_batch(x[batch], True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs).float()
        loss = F.cross_entropy(logits, y[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        loss_sum += loss.item() * len(batch)
        n_correct += (logits.argmax(1) == y[batch]).sum().item()
    return loss_sum / len(order), n_correct / len(order)


def train_classifier(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    prepare_batch,  # (x_batch [b, n, 3], train: bool) -> network inputs
    log: Logger,
    n_epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    eval_batch_size: int = 256,
    schedule: str = "constant",  # see lr_schedule
    decay_frac: float = 0.15,  # wsd: fraction of the run used for the final decay
    on_epoch: Callable[[], str] | None = None,  # extra diagnostics line after every epoch
    optimizer_state: dict | None = None,  # continue from a checkpoint's optimizer (Adam moments)
    save_checkpoint: Callable[[int, dict], None] | None = None,  # (epoch, checkpoint dict) after every epoch
) -> dict:
    """AdamW + lr schedule, bf16 autocast, gradient clipping at norm 1. x, y live on the target device.

    -> dict(history = one record per epoch, best = record of the best test epoch, final_preds = test predictions)
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
        for group in optimizer.param_groups:  # the saved state carries the old run's settings: use this run's
            group.update(lr=lr, weight_decay=weight_decay)
            group.pop("initial_lr", None)  # else the scheduler would keep the old base rate
    steps_per_epoch = math.ceil(len(train_idx) / batch_size)
    total_steps = n_epochs * steps_per_epoch
    warmup_steps = min(500, total_steps // 10)
    decay_start = int((1 - decay_frac) * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_schedule(schedule, total_steps, warmup_steps, decay_start)
    )

    n_params = sum(p.numel() for p in model.parameters())
    decay_info = f" (decay from epoch {decay_start // steps_per_epoch + 1})" if schedule == "wsd" else ""
    log(
        f"params: {n_params / 1e6:.2f}M | train {len(train_idx)} | test {len(test_idx)} | epochs {n_epochs} "
        f"| schedule {schedule}{decay_info}"
    )

    history, best = [], {"test_acc": 0.0}
    for epoch in range(1, n_epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(model, optimizer, scheduler, x, y, train_idx, prepare_batch, batch_size)
        test_loss, test_acc, preds = evaluate(model, x, y, test_idx, prepare_batch, eval_batch_size)
        record = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc, test_loss=test_loss, test_acc=test_acc)
        history.append(record)
        if test_acc >= best["test_acc"]:
            best = dict(record, preds=preds)
        log(
            f"ep {epoch:03d} | train {train_loss:.4f} / {train_acc * 100:5.1f}% "
            f"| test {test_loss:.4f} / {test_acc * 100:5.1f}% | lr {scheduler.get_last_lr()[0]:.1e} "
            f"| {time.time() - start_time:.0f}s"
        )
        if on_epoch is not None:
            log(on_epoch())
        log("")  # blank line between epochs, for readability
        if save_checkpoint is not None:
            save_checkpoint(epoch, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch))
    final_preds = evaluate(model, x, y, test_idx, prepare_batch, eval_batch_size)[2]
    return dict(history=history, best=best, final_preds=final_preds)


# ======================================================================================================================
# invariance check
# ======================================================================================================================


def invariance_check(model: torch.nn.Module, features, n_pts: int, device: str = "cuda") -> list[str]:
    """fp64: how much the output changes under transformations of the input chain.

    ~1e-14 = exact invariance built into features + network; clearly > 0 = only learned via augmentation (or, for
    the mirror, intended: the crossing sign is chiral). Weights are re-drawn from N(0, 0.2): zero-initialised output
    layers would make everything trivially invariant.
    """
    torch.manual_seed(0)
    model = model.double().to(device).eval()
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.2)
    random_walk = torch.randn(3, n_pts, 3, device=device, dtype=torch.float64).cumsum(1) * 0.01
    x = random_walk - random_walk.mean(1, keepdim=True)  # 3 random chains; the features close them via roll

    def run(chain):
        inputs = {key: v.double() if v.is_floating_point() else v for key, v in features(chain).items()}
        return model(inputs)

    reference = run(x)
    q, _ = torch.linalg.qr(torch.randn(3, 3, device=device, dtype=torch.float64))
    rotation = q * torch.linalg.det(q)  # det = -1 would be a reflection
    perm = torch.randperm(n_pts, device=device)
    transformed = {
        "rotation+translation": x @ rotation + 0.1,
        "cyclic shift by 8": x.roll(8, 1),
        "cyclic shift by 3": x.roll(3, 1),
        "reversal": x.flip(1),
        "mirror": x * torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=torch.float64),
        "point permutation": x[:, perm],
    }
    lines = [f"output scale {reference.abs().mean():.3e}"]
    for name, chain in transformed.items():
        lines.append(f"{name:<22} max diff {(run(chain) - reference).abs().max():.2e}")
    return lines
