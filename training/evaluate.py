import argparse

import yaml
from pathlib import Path

from src.utils.config import DEFAULT_CONFIG, load, validate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--adapter", default="outputs/best")
    parser.add_argument("--output", default="outputs/evaluation")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    try:
        cfg = load(args.config)
        cfg["evaluation"]["strength"] = args.strength
        if args.prompt:
            cfg["evaluation"]["prompts"] = args.prompt
        validate(cfg)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.check_config:
        print("Configuration valid")
        parser.exit()
    from src.evaluation.samples import compare
    compare(cfg, args.adapter, Path(args.output), cfg["evaluation"]["prompts"])
