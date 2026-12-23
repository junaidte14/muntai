from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import Muntai
from .config import ExperimentConfig
from .data.batching import StoryBatcher
from .evaluation.evaluator import Evaluator
from .experiment import MuntaiTrainer


def _load_config(path):
    return ExperimentConfig.from_file(path)


def _resolve_device(device):
    """
    Convert the CLI's 'auto' option into the inference API's
    automatic device-selection behavior.
    """
    if device == "auto":
        return None

    return device


def command_validate_config(args):
    config = _load_config(args.config)

    print("CONFIGURATION: VALID")
    print(f"Experiment: {config.experiment_name}")
    print(f"Output directory: {config.output_dir}")
    print(f"Dataset source: {config.dataset.source}")
    print(f"Training steps: {config.training.steps}")

    return 0


def command_train(args):
    config = _load_config(args.config)

    if args.resume:
        config.checkpoint.resume = True

    if args.resume_from:
        config.checkpoint.resume = True
        config.checkpoint.resume_from = args.resume_from

    experiment = MuntaiTrainer(config)

    results = experiment.fit(
        max_steps=args.max_steps,
        export=not args.no_export,
        overwrite_export=args.overwrite_export,
    )

    print("\nEXPERIMENT COMPLETED")
    print("=" * 60)
    print(f"Experiment directory: {results['experiment_dir']}")
    print(f"Dataset directory: {results['dataset_dir']}")
    print(f"Dataset cache hit: {results['dataset_cache_hit']}")

    if results["test_metrics"] is not None:
        print("\nHELD-OUT TEST METRICS")
        print(
            json.dumps(
                results["test_metrics"],
                indent=4,
                default=str,
            )
        )

    if results["inference_dir"]:
        print(f"\nInference model: {results['inference_dir']}")

    print(f"Metadata: {results['metadata_path']}")

    return 0


def command_evaluate(args):
    model_dir = Path(args.model_dir).expanduser()
    dataset_dir = Path(args.dataset_dir).expanduser()

    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}"
        )

    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Prepared dataset directory not found: {dataset_dir}"
        )

    config = _load_config(args.config)

    loaded = Muntai.from_pretrained(
        model_path=str(model_dir),
        device=_resolve_device(config.training.device),
    )

    block_size = int(loaded.config["block_size"])

    batcher = StoryBatcher(
        dataset_dir=dataset_dir,
        split=args.split,
        block_size=block_size,
        seed=config.training.seed,
        pad_token_id=loaded.tokenizer.eos_token_id,
    )

    try:
        evaluator = Evaluator(
            model=loaded.model,
            batcher=batcher,
            config=config.training,
            batch_size=(
                args.batch_size
                if args.batch_size is not None
                else config.training.batch_size
            ),
            num_batches=args.batches,
        )

        metrics = evaluator.evaluate()

        print("\nEVALUATION RESULTS")
        print("=" * 60)
        print(f"Model: {model_dir}")
        print(f"Dataset: {dataset_dir}")
        print(f"Split: {args.split}")
        print(json.dumps(metrics, indent=4, default=str))

        if args.output:
            output_path = Path(args.output).expanduser()
            output_path.parent.mkdir(parents=True, exist_ok=True)

            output_path.write_text(
                json.dumps(metrics, indent=4, default=str),
                encoding="utf-8",
            )

            print(f"\nResults saved to: {output_path}")

    finally:
        batcher.close()

    return 0


def command_generate(args):
    loaded = Muntai.from_pretrained(
        model_path=args.model_dir,
        device=_resolve_device(args.device),
    )

    generated = loaded.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    print("\nGENERATED TEXT")
    print("=" * 60)
    print(generated)

    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="muntai",
        description="Muntai language-model training framework.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # -----------------------------------------------------
    # validate-config
    # -----------------------------------------------------

    validate_parser = subparsers.add_parser(
        "validate-config",
        help="Validate a JSON or YAML experiment configuration.",
    )

    validate_parser.add_argument(
        "--config",
        required=True,
        help="Path to the configuration file.",
    )

    validate_parser.set_defaults(func=command_validate_config)

    # -----------------------------------------------------
    # train
    # -----------------------------------------------------

    train_parser = subparsers.add_parser(
        "train",
        help="Train or resume a Muntai model.",
    )

    train_parser.add_argument(
        "--config",
        required=True,
        help="Path to the experiment configuration.",
    )

    train_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Absolute target training step.",
    )

    train_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the configured checkpoint.",
    )

    train_parser.add_argument(
        "--resume-from",
        default=None,
        help="Explicit checkpoint path.",
    )

    train_parser.add_argument(
        "--no-export",
        action="store_true",
        help="Do not export an inference model after training.",
    )

    train_parser.add_argument(
        "--overwrite-export",
        action="store_true",
        help="Allow overwriting an existing inference export.",
    )

    train_parser.set_defaults(func=command_train)

    # -----------------------------------------------------
    # evaluate
    # -----------------------------------------------------

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate an exported model on a prepared dataset.",
    )

    evaluate_parser.add_argument(
        "--model-dir",
        required=True,
        help="Directory containing the exported inference model.",
    )

    evaluate_parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Prepared dataset directory containing split shards.",
    )

    evaluate_parser.add_argument(
        "--config",
        required=True,
        help="Experiment configuration.",
    )

    evaluate_parser.add_argument(
        "--split",
        default="test",
        choices=["train", "validation", "test"],
    )

    evaluate_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    evaluate_parser.add_argument(
        "--batches",
        type=int,
        default=None,
        help="Number of evaluation batches. Omit to use evaluator defaults.",
    )

    evaluate_parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path.",
    )

    evaluate_parser.set_defaults(func=command_evaluate)

    # -----------------------------------------------------
    # generate
    # -----------------------------------------------------

    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate text from an exported Muntai model.",
    )

    generate_parser.add_argument(
        "--model-dir",
        required=True,
        help="Exported inference model directory.",
    )

    generate_parser.add_argument(
        "--prompt",
        required=True,
        help="Text prompt.",
    )

    generate_parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
    )

    generate_parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )

    generate_parser.add_argument(
        "--top-k",
        type=int,
        default=50,
    )

    generate_parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )

    generate_parser.set_defaults(func=command_generate)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return args.func(args)

    except KeyboardInterrupt:
        print("\nOperation interrupted by user.", file=sys.stderr)
        return 130

    except Exception as exc:
        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())