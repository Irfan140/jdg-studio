import argparse
import json
import os
from pathlib import Path

import yaml

from src.utils.schema import Experiment, Parameters


TRAINING_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = TRAINING_DIR / "configs/train.yaml"


def read_yaml(path):
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return values


def read_config(path):
    path = Path(path)
    config = read_yaml(path)
    for key in ("model", "data"):
        filename = config.get(key + "_config")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Expected a file path for {key}_config")
        config[key] = read_yaml(path.parent / filename)
    root = config["data"].get("root")
    if path.resolve() == DEFAULT_CONFIG and isinstance(root, str) and root.strip():
        config["data"]["root"] = str((TRAINING_DIR / root).resolve())
    return config


def validate(cfg):
    # Keep omitted settings absent so V1 signatures and LoRA defaults stay stable.
    Experiment.model_validate(cfg)
    return cfg


def load(path=DEFAULT_CONFIG):
    return validate(read_config(path))


def apply_params(cfg, params):
    Parameters.model_validate(params)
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
    parser.add_argument("--check-config", action="store_true",
                        help="Validate settings without loading data or starting a GPU")
    args = parser.parse_args()
    try:
        cfg = effective_config(args, tuning)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.check_config:
        print("Configuration valid")
        parser.exit()
    return cfg, args


def effective_config(args, tuning):
    cfg = read_config(args.config)
    for section in ("selection", "mlflow", "tuning"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Expected a mapping for {section}")
    data = cfg["data"]
    if args.data and args.source == "huggingface":
        raise ValueError("--data selects a local folder and conflicts with --source huggingface")
    if args.data or args.source:
        data["source"] = args.source or "local"
    if args.revision is not None:
        if data.get("source", "local") != "huggingface":
            raise ValueError("--revision requires the huggingface source")
        data["revision"] = args.revision
    if data.get("source", "local") == "local":
        data["root"] = args.data or os.getenv("RINGFIR_ROOT") or data.get("root")
        if not data["root"]:
            raise ValueError("Set --data or RINGFIR_ROOT for local data")
    if args.output is not None:
        cfg["output_dir"] = args.output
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
    return validate(cfg)
