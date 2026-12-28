import argparse
import json
import os
from pathlib import Path

import yaml


TRAINING_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = TRAINING_DIR / "configs/train.yaml"


def load(path=DEFAULT_CONFIG):
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    for key in ("model", "data"):
        config[key] = yaml.safe_load((path.parent / config[key + "_config"]).read_text())
    if path.resolve() == DEFAULT_CONFIG and "root" in config["data"]:
        config["data"]["root"] = str((TRAINING_DIR / config["data"]["root"]).resolve())
    return config


def apply_params(cfg, params):
    cfg["model"].update(rank=params["rank"], alpha=params["alpha"])
    cfg["gradient_accumulation"] = params["gradient_accumulation"]
    cfg["learning_rate"] = params["learning_rate"]
    cfg["selection"]["enabled"] = True


def arguments(tuning=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", help="Local dataset directory")
    parser.add_argument("--source", choices=["local", "huggingface"])
    parser.add_argument("--revision", help="Hugging Face dataset tag or commit")
    parser.add_argument("--output")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--no-mlflow", action="store_true")
    if tuning:
        parser.add_argument("--trials", type=int)
    else:
        parser.add_argument("--select", action="store_true")
        parser.add_argument("--params", help="Optuna best_params.json from tune.py")
        parser.add_argument("--resume")
        parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = load(args.config)
    data = cfg["data"]
    if args.data and args.source == "huggingface":
        parser.error("--data selects a local folder and conflicts with --source huggingface")
    if args.data or args.source:
        data["source"] = args.source or "local"
    if args.revision:
        if data.get("source", "local") != "huggingface":
            parser.error("--revision requires the huggingface source")
        data["revision"] = args.revision
    if data.get("source", "local") == "local":
        data["root"] = args.data or os.getenv("RINGFIR_ROOT") or data.get("root")
        if not data["root"]:
            parser.error("Set --data or RINGFIR_ROOT for local data")
    cfg["output_dir"] = args.output or cfg["output_dir"]
    if args.no_mlflow:
        cfg["mlflow"]["enabled"] = False
    if not tuning and args.select:
        cfg["selection"]["enabled"] = True
    if not tuning and args.params:
        apply_params(cfg, json.loads(Path(args.params).read_text()))
    if args.lr is not None:
        cfg["learning_rate"] = args.lr
    if args.steps is not None:
        if tuning:
            cfg["tuning"]["steps"] = args.steps
        else:
            cfg["max_steps"] = args.steps
    if tuning and args.trials is not None:
        cfg["tuning"]["trials"] = args.trials
    return cfg, args
