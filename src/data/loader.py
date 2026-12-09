"""Loader for the AnnoCTR dataset in ner_bio format.

The six label columns of a ner_bio file:
    Col 1: general named-entity layer (ORG, LOC, SECTOR)
    Col 2: CodeSnippet
    Col 3: TIMEX (DATE)
    Col 4: explicit cyber layer (CON, GROUP, MALWARE, TACTIC, TECHNIQUE, TOOL)
    Col 5: implicit cyber layer (TACTIC, TECHNIQUE)
    Col 6: merged view of all layers

The project uses Col 1 for ORG and LOC and Col 4 for MALWARE and GROUP;
every other annotation is remapped to 'O'.
"""

from dataclasses import dataclass
from pathlib import Path

from src.utils.paths import NER_BIO_DIR


COL_GENERAL = 0
COL_CYSEC = 3

TARGET_CLASSES = ["MALWARE", "GROUP", "ORG", "LOC"]

SPLIT_FILES = {
    "train": "train.bio",
    "dev": "dev.bio",
    "test": "test.bio",
}


@dataclass
class Token:
    text: str
    raw_labels: list[str]
    target_label: str = "O"


@dataclass
class Document:
    tokens: list[Token]

    def __len__(self) -> int:
        return len(self.tokens)


def parse_bio_file(path: Path) -> list[Document]:
    """Parse a ner_bio file into documents, keeping all six label columns.

    Documents are separated by a `<DOCSTART>` marker in the first column.
    Blank lines separate sentences within a document and are skipped.
    """
    documents: list[Document] = []
    current_tokens: list[Token] = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue

            parts = line.split("\t")
            text = parts[0]
            raw_labels = parts[1:] if len(parts) > 1 else []

            if text == "<DOCSTART>":
                if current_tokens:
                    documents.append(Document(tokens=current_tokens))
                    current_tokens = []
            else:
                current_tokens.append(Token(text=text, raw_labels=raw_labels))

        if current_tokens:
            documents.append(Document(tokens=current_tokens))

    return documents


def assign_target_labels(documents: list[Document]) -> list[Document]:
    """Set `target_label` on every token, in place.

    ORG and LOC come from Col 1, MALWARE and GROUP from Col 4; all other
    annotations become 'O'. When both columns carry a target class on the
    same token, the cyber-specific annotation takes precedence.
    """
    for doc in documents:
        for token in doc.tokens:
            if not token.raw_labels:
                continue

            general_label = (
                token.raw_labels[COL_GENERAL]
                if len(token.raw_labels) > COL_GENERAL
                else "O"
            )
            cysec_label = (
                token.raw_labels[COL_CYSEC]
                if len(token.raw_labels) > COL_CYSEC
                else "O"
            )

            general_class = (
                general_label[2:] if general_label.startswith(("B-", "I-")) else None
            )
            cysec_class = (
                cysec_label[2:] if cysec_label.startswith(("B-", "I-")) else None
            )

            if cysec_class in ("MALWARE", "GROUP"):
                token.target_label = cysec_label
            elif general_class in ("ORG", "LOC"):
                token.target_label = general_label
            else:
                token.target_label = "O"

    return documents


def load_split_with_target_labels(split: str) -> list[Document]:
    """Load a split ('train', 'dev' or 'test') with the four target labels."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Invalid split '{split}'. Use one of: {list(SPLIT_FILES.keys())}")

    path = NER_BIO_DIR / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    documents = parse_bio_file(path)
    documents = assign_target_labels(documents)
    return documents


def get_target_label_set() -> list[str]:
    """Return the 9 BIO labels in canonical order: O, then B-X, I-X per class."""
    labels = ["O"]
    for class_name in TARGET_CLASSES:
        labels.append(f"B-{class_name}")
        labels.append(f"I-{class_name}")
    return labels


if __name__ == "__main__":
    for split in SPLIT_FILES:
        docs = load_split_with_target_labels(split)
        print(f"{split}: {len(docs)} documents")