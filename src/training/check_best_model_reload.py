"""Measure how the Trainer restores the best checkpoint at the end of training.

With `load_best_model_at_end`, the restore is non-strict and prints "missing"
and "unexpected" keys when tensor names differ. The message alone does not
tell whether the names are converted afterwards (cosmetic warning) or the
affected tensors keep their last-step values (a mixed model). The probe:
load the checkpoint with `from_pretrained` as reference; build a probe from
the pretrained base model, whose weights differ almost everywhere; let the
Trainer restore the checkpoint into it with the method it calls at the end
of training; list the tensors still different from the reference.

The private `_load_best_model` is called on purpose, since that code path is
what is being tested; if it is renamed the script fails loudly.

Usage:
    python -m src.training.check_best_model_reload \\
        --checkpoint outputs/runs/roberta_seed1024/checkpoint-245 \\
        --base-model roberta-base
"""

import argparse
import tempfile
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForTokenClassification, Trainer, TrainingArguments


def _snapshot(model) -> dict[str, torch.Tensor]:
    """Return a CPU copy of a model's tensors.

    `state_dict()` returns live references that the restore modifies in
    place; without `clone()` the before/after comparison would be void.
    """
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _differing_keys(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> list[str]:
    """Return the keys of `a` whose tensor differs from the one in `b`."""
    return [k for k, tensor in a.items() if not torch.equal(tensor, b[k])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Checkpoint whose restore to check.",
    )
    parser.add_argument(
        "--base-model",
        required=True,
        help="Pretrained model used to build the probe. It must have "
        "the same architecture as the checkpoint but different weights.",
    )
    parser.add_argument("--num-labels", type=int, default=9)
    args = parser.parse_args()

    print(f"transformers: {transformers.__version__}")
    print(f"checkpoint  : {args.checkpoint}")
    print(f"probe from  : {args.base_model}")

    reference_model = AutoModelForTokenClassification.from_pretrained(str(args.checkpoint))
    reference = _snapshot(reference_model)

    probe_model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, num_labels=args.num_labels
    )
    before = _snapshot(probe_model)

    # Tensors already equal before the restore cannot show whether it worked
    differing_before = _differing_keys(reference, before)
    print(
        f"\n  total tensors                       : {len(reference)}"
        f"\n  tensors differing BEFORE the restore: {len(differing_before)}"
    )
    if len(differing_before) < len(reference):
        identical_before = [k for k in reference if k not in differing_before]
        print(
            f"  [note] {len(identical_before)} tensors were already identical "
            f"before the restore (e.g. {identical_before[:2]}): the test says "
            "nothing about them."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        training_args = TrainingArguments(output_dir=tmp_dir, report_to="none")
        trainer = Trainer(model=probe_model, args=training_args)
        trainer.state.best_model_checkpoint = str(args.checkpoint)

        if not hasattr(trainer, "_load_best_model"):
            raise RuntimeError(
                "The Trainer of this transformers version does not expose "
                "_load_best_model: the restore path has changed and "
                "this script must be updated before it can be trusted."
            )

        print("\n  Restoring the checkpoint into the probe...")
        trainer._load_best_model()

    after = _snapshot(probe_model)
    not_restored = _differing_keys(reference, after)

    layer_norm_keys = [k for k in reference if ".LayerNorm." in k]
    layer_norm_not_restored = [k for k in not_restored if ".LayerNorm." in k]

    print(
        f"\n  tensors differing AFTER the restore : {len(not_restored)}"
        f"\n  of which LayerNorm                  : "
        f"{len(layer_norm_not_restored)} / {len(layer_norm_keys)}"
    )
    if not_restored:
        print(f"    examples: {not_restored[:3]}")

    print()
    if not not_restored:
        print(
            "  VERDICT: restore COMPLETE. All probe tensors match the "
            "checkpoint. The missing and unexpected key messages printed at "
            "the end of training are cosmetic: the name conversion is applied "
            "after the comparison that produces them. The model evaluated at "
            "the end of the run is the best checkpoint, even when it is not "
            "the last step."
        )
    elif set(not_restored) == set(layer_norm_keys):
        print(
            "  VERDICT: restore PARTIAL, and the tensors not restored are "
            "exactly the LayerNorm ones. The model left in trainer.model at "
            "the end of training is a mix of the best checkpoint and the last "
            "step. Runs where the two coincide are not affected; the others "
            "must be re-evaluated from the checkpoint."
        )
    else:
        print(
            f"  VERDICT: restore PARTIAL on {len(not_restored)} tensors, "
            "not limited to LayerNorm. Investigate before drawing "
            "conclusions about the runs."
        )


if __name__ == "__main__":
    main()