"""Integrity check of the checkpoints produced by a training run.

The verdict rests on one check: reloading the file with `from_pretrained`,
the canonical loading path, returns exactly the tensors stored in it, with
identical values. The script also reports how many tensors use the legacy
LayerNorm names (`gamma`/`beta` instead of `weight`/`bias`), a serialization
convention of the library, and whether the best checkpoint is the last step.
Whether the recorded metrics belong to the checkpoint needs inference and is
checked by `src/evaluation/reevaluate_run.py`.

Usage:
    python -m src.training.check_checkpoint --run outputs/runs/securebert_seed42
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification


# Legacy LayerNorm suffixes and their PyTorch names, the same conversion
# that `from_pretrained` applies on loading
LEGACY_SUFFIX_MAP = {".gamma": ".weight", ".beta": ".bias"}


def _canonical_key(key: str) -> str:
    """Convert a checkpoint key to the name the model expects.

    Only the final suffix is rewritten, so module names that happen to
    contain 'beta' or 'gamma' are left alone.
    """
    for legacy, modern in LEGACY_SUFFIX_MAP.items():
        if key.endswith(legacy):
            return key[: -len(legacy)] + modern
    return key


def _load_checkpoint_state_dict(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    """Load a checkpoint state dict, from safetensors or pytorch_model.bin."""
    safetensors_path = checkpoint_dir / "model.safetensors"
    if safetensors_path.exists():
        from safetensors.torch import load_file

        return load_file(str(safetensors_path))

    bin_path = checkpoint_dir / "pytorch_model.bin"
    if bin_path.exists():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)

    raise FileNotFoundError(
        f"No weight file found in {checkpoint_dir} "
        "(expected model.safetensors or pytorch_model.bin)."
    )


def _last_training_step(metrics: dict) -> int | None:
    """Return the last training step in the Trainer log.

    If the best checkpoint is the last step, the in-memory model at the end
    of training already equals it and a partial restore has no effect.
    """
    steps = [entry["step"] for entry in metrics.get("epoch_log", []) if "step" in entry]
    return max(steps) if steps else None


def check_run(run_dir: Path) -> bool:
    """Check one run and print the report; True if the reload is faithful."""
    print(f"\n=== {run_dir.name} ===")

    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        print(f"  [FAIL] {metrics_path} not found: run incomplete or deleted.")
        return False

    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    best_checkpoint = metrics.get("best_checkpoint_path")
    if not best_checkpoint:
        print("  [FAIL] best_checkpoint_path missing from metrics.json.")
        return False

    checkpoint_dir = Path(best_checkpoint)
    if not checkpoint_dir.exists():
        print(f"  [FAIL] checkpoint not found on disk: {checkpoint_dir}")
        return False

    print(f"  model      : {metrics['run']['model_name']} (seed {metrics['run']['seed']})")
    print(f"  checkpoint : {checkpoint_dir.name}")

    # --- Legacy naming in the file -----------------------------------------
    state_dict = _load_checkpoint_state_dict(checkpoint_dir)
    legacy_keys = [k for k in state_dict if _canonical_key(k) != k]
    print(f"  tensors in the checkpoint       : {len(state_dict)}")
    print(f"  tensors with legacy naming      : {len(legacy_keys)}")
    if legacy_keys:
        print(f"    examples: {legacy_keys[:3]}")

    # --- Informative: is the best checkpoint the last step? ----------------
    # Trainer folders are named checkpoint-<step>
    try:
        best_step = int(checkpoint_dir.name.split("-")[-1])
    except ValueError:
        best_step = None
    last_step = _last_training_step(metrics)
    coincidence = "match" if best_step == last_step else "differ"
    print(f"  best step / last step           : {best_step} / {last_step} ({coincidence})")

    # The Trainer's end-of-training restore skips the LayerNorm name
    # conversion (see check_best_model_reload.py), so when the best is not the
    # last step the evaluated model was a mix of two steps. Runs that record
    # `eval_model_source` reloaded the checkpoint and are not affected.
    if best_step != last_step and metrics.get("eval_model_source") is None:
        print(
            "  [WARN] Best differs from the last step and evaluation ran "
            "without an explicit checkpoint reload: the model evaluated "
            "by the run was a mix of the two steps. Check the equivalence "
            f"with: python -m src.evaluation.reevaluate_run --run {run_dir}"
        )


    # --- from_pretrained reloads faithfully ---------------------------------
    # The path used to re-evaluate a checkpoint later: an unmatched tensor
    # would make those numbers incomparable with the run's
    model = AutoModelForTokenClassification.from_pretrained(str(checkpoint_dir))
    model_state = model.state_dict()

    unmatched: list[str] = []
    mismatched: list[str] = []
    for key, tensor in state_dict.items():
        canonical = _canonical_key(key)
        if canonical not in model_state:
            unmatched.append(key)
        elif not torch.equal(tensor, model_state[canonical].cpu()):
            mismatched.append(canonical)

    if unmatched or mismatched:
        print(
            f"  [FAIL] Unfaithful reload with from_pretrained: "
            f"{len(unmatched)} tensors without a match, "
            f"{len(mismatched)} with different values."
        )
        for key in (unmatched + mismatched)[:5]:
            print(f"    - {key}")
        reload_ok = False
    else:
        print(
            f"  [OK  ] from_pretrained faithfully reloads all "
            f"{len(state_dict)} tensors of the checkpoint (legacy naming included)."
        )
        reload_ok = True

    return reload_ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        nargs="+",
        required=True,
        help="One or more run folders to check.",
    )
    args = parser.parse_args()

    results = {run_dir.name: check_run(run_dir) for run_dir in args.run}

    failed = [name for name, ok in results.items() if not ok]
    print()
    if failed:
        print(f"VERDICT: FAIL on {failed}.")
    else:
        print(
            f"VERDICT: all {len(results)} checked checkpoints are "
            "intact and reload faithfully."
        )


if __name__ == "__main__":
    main()