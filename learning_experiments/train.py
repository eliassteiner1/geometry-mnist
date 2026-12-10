"""Train (or evaluate / check) any network on any feature set.

  python train.py --list                                   presets, networks, feature sets
  python train.py 03_03                                    rerun a preset as logged (see presets.py)
  python train.py 03_03 --features knn_regions_raw --set coarse_mode=notri k=8 --epochs 10
  python train.py --model PlainTransformer --features distance_rows --set embed_norm=True
  python train.py 03_03 --eval stage03_ver03_knn_region_pairformer_n128_k16_r32.pt     test accuracy of a checkpoint
  python train.py 03_03 --check                            invariance check (fp64, random weights)
  python train.py 04_02 --init stage04_..._rungA.pt --schedule decay --epochs 4 --tag _cooldown
                                                           cooldown branch of a constant run (exploration default:
                                                           constant lr; branch a short decay once the curve flattens)

--set key=value goes to the network's constructor if it has that argument, else to the feature set, else to the run
settings (n_pts, noise, center, shuffle, ...). Values are Python literals (16, 1e-3, True, 'notri') or plain strings.
Checkpoints and --init / --eval paths are relative to learning_experiments/results/ unless they exist as given.
Checkpoints: <log name>.pt after every epoch (latest; weights + optimizer state, so --init continues the run exactly),
plus <log name>_epNNN.pt every checkpoint_every epochs (--set checkpoint_every=5; 0 = none).
"""

import ast
import inspect
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

import torch
import tyro
from knotml_commons.data import LOG_DIR, class_names, load_dataset, make_prepare, trajectory_split
from knotml_commons.features import FEATURE_SETS, feature_dims
from knotml_commons.training import (
    SCHEDULES,
    Logger,
    accuracy_by_save_index,
    confusion_matrix,
    evaluate,
    format_confusion,
    invariance_check,
    load_checkpoint,
    train_classifier,
)
from networks import NETWORKS
from presets import DEFAULTS, PRESETS

DEVICE = "cuda"
COMMAND_LINE_SETTINGS = ["model", "features", "n_pts", "noise", "lr", "batch_size", "schedule", "init"]

# the allowed names as types: tyro shows them as choices in --help and rejects anything else
PresetName = Literal[tuple(PRESETS)]
NetworkName = Literal[tuple(NETWORKS)]
FeatureSetName = Literal[tuple(FEATURE_SETS)]


# ======================================================================================================================
# command line -> run config
# ======================================================================================================================


@dataclass
class Args:
    """Train (or evaluate / check) any network on any feature set. See the module docstring of train.py."""

    preset: tyro.conf.Positional[PresetName | None] = None
    """experiment number from presets.py, e.g. 03_03"""
    model: NetworkName | None = None
    """network class (networks/); overrides the preset's"""
    features: FeatureSetName | None = None
    """feature set (knotml_commons/features.py); overrides the preset's"""
    set: list[str] = field(default_factory=list)
    """KEY=VALUE settings for the network, the feature set or the run (first one that has the key)"""
    epochs: int | None = None
    n_pts: int | None = None
    noise: float | None = None
    lr: float | None = None
    batch_size: int | None = None
    schedule: Literal[SCHEDULES] | None = None
    """constant (default: exploration), wsd (logged presets), decay (cooldown branch, use with --init), cosine"""
    init: str | None = None
    """start from these weights (the optimizer starts fresh)"""
    tag: str = ""
    """appended to the log name"""
    eval_checkpoint: Annotated[str | None, tyro.conf.arg(name="eval", metavar="CKPT")] = None
    """only evaluate this checkpoint on the test set"""
    check: bool = False
    """only run the invariance check"""
    list_all: Annotated[bool, tyro.conf.arg(name="list")] = False
    """list presets, networks and feature sets"""


def parse_value(text: str):
    """'16' -> 16, 'True' -> True, "'notri'" -> 'notri'; anything that is no Python literal stays a string"""
    try:
        return ast.literal_eval(text)
    except ValueError, SyntaxError:
        return text


def apply_set_overrides(cfg: dict, overrides: list[str]) -> list[str]:
    """route every --set key=value to the network, the feature set or the run settings (first one that has the key).
    -> the log name suffixes"""
    network_params = inspect.signature(NETWORKS[cfg["model"]]).parameters
    feature_params = inspect.signature(FEATURE_SETS[cfg["features"]]).parameters
    suffixes = []
    for item in overrides:
        key, _, raw_value = item.partition("=")
        value = parse_value(raw_value)
        if key in network_params:
            cfg["model_args"][key] = value
        elif key in feature_params:
            cfg["feature_args"][key] = value
        elif key in DEFAULTS:
            cfg[key] = value
        else:
            raise SystemExit(f"--set {key}: not an argument of {cfg['model']}, of {cfg['features']} or a run setting")
        suffixes.append(f"_{key}{value}")
    # a preset's feature options may not fit a feature set chosen with --features
    cfg["feature_args"] = {key: v for key, v in cfg["feature_args"].items() if key in feature_params}
    return suffixes


def resolve_config(args: Args) -> dict:
    """DEFAULTS < preset < command line -> one run config, including the log name"""
    if args.preset is None and (args.model is None or args.features is None):
        raise SystemExit("give a preset, or --model and --features (python train.py --list)")
    cfg = {**DEFAULTS, **PRESETS.get(args.preset, {})}
    cfg["model_args"], cfg["feature_args"] = dict(cfg["model_args"]), dict(cfg["feature_args"])  # don't edit presets

    suffixes = []
    for key in COMMAND_LINE_SETTINGS:
        value = getattr(args, key)
        if value is None:
            continue
        cfg[key] = value
        if key in ("model", "features"):
            suffixes.append(f"_{value}")
        elif key != "init":
            suffixes.append(f"_{key}{value}")
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    suffixes += apply_set_overrides(cfg, args.set)

    if args.preset is None:  # free combination: network and feature set are already in the base name
        cfg["name"] = f"free_{cfg['model']}_{cfg['features']}_n{cfg['n_pts']}" + args.tag
    else:
        cfg["name"] = cfg["name"] + "".join(suffixes) + args.tag
    return cfg


# ======================================================================================================================
# actions
# ======================================================================================================================


def checkpoint_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.exists() else LOG_DIR / path


def build(cfg: dict):
    """-> network, feature function (with its options bound), input shapes"""
    features = partial(FEATURE_SETS[cfg["features"]], **cfg["feature_args"])
    dims = feature_dims(features, cfg["n_pts"])
    network = NETWORKS[cfg["model"]](dims, **cfg["model_args"])
    return network, features, dims


def list_everything() -> None:
    print("presets:")
    for key, preset in PRESETS.items():
        print(f"  {key:<20} {preset['model']:<24} {preset['features']:<20} -> {preset['name']}")
    print("networks:    ", ", ".join(NETWORKS))
    print("feature sets:", ", ".join(FEATURE_SETS))


def load_data():
    """full 1024-point chains on the GPU (subsampled per batch with a random offset) + the trajectory split"""
    x, y, trajectory_ids = load_dataset()
    train_idx, test_idx = trajectory_split(trajectory_ids)
    return x.to(DEVICE), y.to(DEVICE), train_idx.to(DEVICE), test_idx.to(DEVICE)


def run_eval(network, features, cfg: dict, checkpoint: str) -> None:
    """test loss / accuracy, confusion matrix and leakage check of a saved checkpoint"""
    prepare = make_prepare(features, cfg["n_pts"], cfg["noise"], cfg["center"], cfg["shuffle"])
    x, y, _, test_idx = load_data()
    network.load_state_dict(load_checkpoint(checkpoint_path(checkpoint), DEVICE)[0])
    loss, acc, preds = evaluate(network, x, y, test_idx, prepare, cfg["eval_batch_size"])
    print(f"{checkpoint}: test loss {loss:.4f} | test acc {acc * 100:.2f}%")
    print(format_confusion(confusion_matrix(preds, y[test_idx]).cpu(), class_names()))
    print(accuracy_by_save_index(preds, y, test_idx))


def run_training(network, features, dims: dict, cfg: dict) -> None:
    """train, log every epoch, then the confusion matrix + leakage check; saves <log name>.pt"""
    prepare = make_prepare(features, cfg["n_pts"], cfg["noise"], cfg["center"], cfg["shuffle"])
    x, y, train_idx, test_idx = load_data()
    log = Logger(cfg["name"])
    log({key: v for key, v in cfg.items() if key != "name"})
    log("dims:", dims)
    optimizer_state = None
    if cfg["init"]:
        model_state, optimizer_state = load_checkpoint(checkpoint_path(cfg["init"]), DEVICE)
        network.load_state_dict(model_state)
        log(f"initialized from {cfg['init']}" + (" (with optimizer state)" if optimizer_state else " (weights only)"))

    def save_checkpoint(epoch: int, checkpoint: dict) -> None:
        torch.save(checkpoint, log.path.with_suffix(".pt"))  # latest
        if cfg["checkpoint_every"] and epoch % cfg["checkpoint_every"] == 0:
            torch.save(checkpoint, log.path.with_name(f"{log.path.stem}_ep{epoch:03d}.pt"))

    on_epoch = None
    if hasattr(network, "diagnostics"):  # optional per-network diagnostics on 256 fixed test samples

        def on_epoch():
            network.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return network.diagnostics(prepare(x[test_idx[:256]], False))

    result = train_classifier(
        network, x, y, train_idx, test_idx, prepare, log,
        n_epochs=cfg["epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"], eval_batch_size=cfg["eval_batch_size"],
        schedule=cfg["schedule"], on_epoch=on_epoch, optimizer_state=optimizer_state, save_checkpoint=save_checkpoint,
    )  # fmt: skip
    log(f"\nbest test acc {result['best']['test_acc'] * 100:.2f}% at epoch {result['best']['epoch']}")
    log("confusion (final epoch, test):")
    log(format_confusion(confusion_matrix(result["final_preds"], y[test_idx]).cpu(), class_names()))
    log("test acc vs. position in trajectory (leakage check):")
    log(accuracy_by_save_index(result["final_preds"], y, test_idx))


def main() -> None:
    args = tyro.cli(Args, description=__doc__, config=(tyro.conf.FlagCreatePairsOff,))  # --check, no --no-check
    if args.list_all:
        list_everything()
        return
    cfg = resolve_config(args)
    torch.manual_seed(0)
    network, features, dims = build(cfg)
    if args.check:
        print(f"{cfg['model']} on {cfg['features']} {cfg['feature_args']}, n_pts {cfg['n_pts']}")
        print("\n".join(invariance_check(network, features, cfg["n_pts"], DEVICE)))
        return
    network = network.to(DEVICE)
    if getattr(network, "channels_last", False):
        network = network.to(memory_format=torch.channels_last)
    if args.eval_checkpoint:
        run_eval(network, features, cfg, args.eval_checkpoint)
    else:
        run_training(network, features, dims, cfg)


if __name__ == "__main__":
    main()
