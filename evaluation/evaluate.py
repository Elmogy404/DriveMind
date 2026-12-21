"""Convenience entry point for evaluating a DriveMind model or bundle.

The canonical evaluator lives in :mod:`evaluation.evaluate_ppo`.  This module
adds a small bundle-oriented wrapper so a self-contained artifact directory
(``model.zip``, ``vecnormalize.pkl``, ``run_config.json``) can be evaluated
without manually copying its config flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from evaluation.evaluate_ppo import parse_args, run_evaluation


def bundle_arguments(
    bundle_dir: Path,
    *,
    episodes: int = 100,
    start_seed: int = 200_000,
    output_dir: Optional[Path] = None,
    device: str = "cpu",
) -> list[str]:
    """Translate a bundle directory into evaluate_ppo CLI arguments."""
    bundle_dir = Path(bundle_dir)
    model = bundle_dir / "model.zip"
    vecnormalize = bundle_dir / "vecnormalize.pkl"
    config_json = bundle_dir / "run_config.json"
    for path in (model, vecnormalize):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not config_json.is_file():
        raise FileNotFoundError(config_json)
    target = Path(output_dir) if output_dir is not None else bundle_dir / "evaluation"
    return [
        "--model",
        str(model),
        "--vecnormalize",
        str(vecnormalize),
        "--config-json",
        str(config_json),
        "--episodes",
        str(int(episodes)),
        "--start-seed",
        str(int(start_seed)),
        "--output-dir",
        str(target),
        "--device",
        device,
    ]


def evaluate_bundle(
    bundle_dir: Path,
    *,
    episodes: int = 100,
    start_seed: int = 200_000,
    output_dir: Optional[Path] = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate a bundle and return the summary dictionary."""
    argv = bundle_arguments(
        bundle_dir,
        episodes=episodes,
        start_seed=start_seed,
        output_dir=output_dir,
        device=device,
    )
    args = parse_args(argv)
    return run_evaluation(args)


def parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=200_000)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_cli_args(argv)
    summary = evaluate_bundle(
        args.bundle,
        episodes=args.episodes,
        start_seed=args.start_seed,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(summary["metrics"]["success_rate"])


if __name__ == "__main__":
    main(sys.argv[1:])
