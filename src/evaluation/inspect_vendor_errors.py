"""Break down the dev errors of a run by CTI vendor.

The 5 vendors of the dataset (Intel471, Lab52, Proofpoint, QuoIntelligence,
ZScaler) differ widely in writing style, layout and entity density; with 16
dev documents, 2-3 atypical documents from one vendor can sink or inflate
the mean F1 of a class. Each raw text file gets its vendor from its name,
and each parsed document (doc_id 0..15, as in predictions_dev.json) is
matched to a file by the overlap of their first tokens, which holds even if
the dataset reorders or renames its files. Gold, pred, match, miss and
spurious are then summed per (vendor, class). Spans come from
`entities_by_class` with strict IOB2 semantics, as the table header states:
in non-strict mode an orphan `I-X` would change `pred`, and with it `match`,
`spurious` and the F1 per vendor.

Usage:
    python -m src.evaluation.inspect_vendor_errors \\
        --predictions outputs/runs/roberta_seed42/predictions_dev.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.data.loader import TARGET_CLASSES, load_split_with_target_labels
from src.evaluation.entities import entities_by_class
from src.utils.paths import ANNOCTR_DIR

# Case-insensitive substring match; a specific pattern must come before its
# prefixes ("quointelligence" before "quo")
VENDOR_PATTERNS: list[tuple[str, str]] = [
    ("intel471", "Intel471"),
    ("lab52", "Lab52"),
    ("proofpoint", "ProofPoint"),
    ("quointelligence", "QuoIntelligence"),
    ("quo", "QuoIntelligence"),
    ("zscaler", "ZScaler"),
]


def detect_vendor_from_filename(filename: str) -> str:
    """Infer the vendor from a substring of the file name.

    Without a match it returns "Unknown (<filename>)" instead of a silent
    default, so a missing vendor shows up in the report.
    """
    name_lower = filename.lower()
    for pattern, canonical in VENDOR_PATTERNS:
        if pattern in name_lower:
            return canonical
    return f"Unknown ({filename})"


def first_token_signature(tokens: list[str], n: int = 30) -> set[str]:
    """Return the set of the first n alphanumeric tokens, lowercased.

    A set, because the raw file (whitespace split) and the .bio file
    (punctuation split off) differ on single words ("malware," vs "malware"
    + ",") but share most meaningful words. Tokens with no alphanumeric
    character are dropped: every document has them, so they would spoil the
    matching.
    """
    result: set[str] = set()
    for t in tokens[: n * 3]:  # Oversample to make up for the filter
        t_low = t.lower().strip()
        if t_low and any(c.isalnum() for c in t_low):
            result.add(t_low)
        if len(result) >= n:
            break
    return result


def build_doc_id_to_vendor(text_dir: Path) -> dict[int, str]:
    """Map each dev doc_id (0..N-1) to a vendor name.

    Each text file in `text_dir` gets a vendor from its name and a signature
    from its first tokens; each Document from the loader, in .bio parsing
    order, takes the vendor of the unused file with the largest overlap. The
    .bio order need not follow the files on disk, so matching by content is
    safer than assuming an alphabetical or date order.
    """
    documents = load_split_with_target_labels("dev")

    file_signatures: list[tuple[Path, str, set[str]]] = []
    for file_path in sorted(text_dir.iterdir()):
        if not file_path.is_file():
            continue
        text = file_path.read_text(encoding="utf-8", errors="replace")
        raw_tokens = text.split()
        signature = first_token_signature(raw_tokens)
        vendor = detect_vendor_from_filename(file_path.name)
        file_signatures.append((file_path, vendor, signature))

    doc_id_to_vendor: dict[int, str] = {}
    used_paths: set[Path] = set()

    for doc_id, doc in enumerate(documents):
        doc_signature = first_token_signature([t.text for t in doc.tokens])

        best_score = 0
        best_match: tuple[Path, str] | None = None
        for file_path, vendor, sig in file_signatures:
            if file_path in used_paths:
                continue
            overlap = len(doc_signature & sig)
            if overlap > best_score:
                best_score = overlap
                best_match = (file_path, vendor)

        # Below 5 shared tokens the match is unreliable: report "Unmatched"
        # rather than assign the document to an arbitrary vendor
        if best_match is None or best_score < 5:
            doc_id_to_vendor[doc_id] = "Unmatched"
            continue

        matched_path, vendor = best_match
        used_paths.add(matched_path)
        doc_id_to_vendor[doc_id] = vendor

    return doc_id_to_vendor




def _safe_f1(match: int, gold: int, pred: int) -> float | None:
    """Return the entity-level F1, or None when there is no gold and no prediction.

    None lets the final table tell an absent class from an F1 of zero.
    """
    if gold == 0 and pred == 0:
        return None
    precision = match / pred if pred else 0.0
    recall = match / gold if gold else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to the predictions_dev.json file written by train.py.",
    )
    parser.add_argument(
        "--text-dir",
        type=Path,
        default=ANNOCTR_DIR / "text" / "dev",
        help="Folder with the raw text files of the dev split.",
    )
    args = parser.parse_args()

    if not args.text_dir.exists():
        raise FileNotFoundError(
            f"Folder of the dev text files not found: {args.text_dir}"
        )

    print(f"Building the doc_id -> vendor map from {args.text_dir}")
    doc_id_to_vendor = build_doc_id_to_vendor(args.text_dir)

    print("\ndoc_id -> vendor map:")
    for doc_id in sorted(doc_id_to_vendor.keys()):
        print(f"  doc {doc_id:>3}: {doc_id_to_vendor[doc_id]}")

    with open(args.predictions) as f:
        docs = json.load(f)

    # (vendor, class) -> (gold, pred, match)
    stats: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"gold": 0, "pred": 0, "match": 0})
    )
    docs_per_vendor: dict[str, int] = defaultdict(int)
    tokens_per_vendor: dict[str, int] = defaultdict(int)

    for d in docs:
        doc_id = d["document_id"]
        vendor = doc_id_to_vendor.get(doc_id, "Unmatched")
        docs_per_vendor[vendor] += 1
        tokens_per_vendor[vendor] += len(d["tokens"])

        gold = entities_by_class(d["gold"])
        pred = entities_by_class(d["predicted"])

        for c in TARGET_CLASSES:
            stats[vendor][c]["gold"] += len(gold[c])
            stats[vendor][c]["pred"] += len(pred[c])
            stats[vendor][c]["match"] += len(gold[c] & pred[c])

    # Compact summary, one row per vendor
    print("\n=== Summary per vendor (strict entity-level F1 per class) ===")
    header = (
        f"{'Vendor':<18} {'#doc':>5} {'#tok':>8} | "
        f"{'MALWARE':>8} {'GROUP':>8} {'ORG':>8} {'LOC':>8} {'Micro':>8}"
    )
    print(header)
    print("-" * len(header))

    for vendor in sorted(docs_per_vendor.keys(), key=lambda v: -docs_per_vendor[v]):
        row = f"{vendor:<18} {docs_per_vendor[vendor]:>5} {tokens_per_vendor[vendor]:>8} | "

        total_match = 0
        total_gold = 0
        total_pred = 0

        for c in TARGET_CLASSES:
            m = stats[vendor][c]["match"]
            g = stats[vendor][c]["gold"]
            p = stats[vendor][c]["pred"]
            total_match += m
            total_gold += g
            total_pred += p
            f1 = _safe_f1(m, g, p)
            row += f"{f1 * 100 if f1 is not None else 0:>7.2f}{' ' if f1 is not None else '*'} "

        micro_f1 = _safe_f1(total_match, total_gold, total_pred)
        row += f"{micro_f1 * 100 if micro_f1 is not None else 0:>8.2f}"
        print(row)

    print("  (* = class absent from gold and pred for the vendor)")

    # Counts per vendor and class
    print("\n=== Detailed counts (gold / pred / exact matches) per vendor ===")
    for vendor in sorted(docs_per_vendor.keys(), key=lambda v: -docs_per_vendor[v]):
        print(
            f"\n  {vendor} "
            f"({docs_per_vendor[vendor]} documents, {tokens_per_vendor[vendor]} tokens):"
        )
        for c in TARGET_CLASSES:
            m = stats[vendor][c]
            miss = m["gold"] - m["match"]
            spurious = m["pred"] - m["match"]
            print(
                f"    {c:8s}: gold={m['gold']:>4}  pred={m['pred']:>4}  "
                f"match={m['match']:>4}  miss={miss:>4}  spurious={spurious:>4}"
            )

    # These sums must equal the split totals, or the matching or the
    # aggregation has a bug
    total_gold_all = sum(
        stats[v][c]["gold"] for v in stats for c in TARGET_CLASSES
    )
    total_pred_all = sum(
        stats[v][c]["pred"] for v in stats for c in TARGET_CLASSES
    )
    print(
        f"\n[sanity] total aggregated gold entities: {total_gold_all}, "
        f"total pred: {total_pred_all}"
    )


if __name__ == "__main__":
    main()