"""Dictionary (gazetteer) matching on tokenized documents.

The dataset's word segmentation is not known in advance: "APT-C-36" may be one
token or five. Windows of consecutive words are therefore compared, after
normalization (lowercase, no spaces), with keys normalized the same way, so
"Cobalt Strike", "cobalt strike" and "CobaltStrike" all match `cobaltstrike`.
Comparing whole windows keeps word boundaries: "LazarusGate" does not match
`lazarus`. The cost is that ["Cobalt", "Strike"] and "CobaltStrike" become
indistinguishable, acceptable for cyber names whose spelling varies.

Matching is leftmost-longest, so the spans never overlap, as BIO requires.
"""

from pathlib import Path

from src.baseline.spans import SOURCE_GAZETTEER, EntitySpan


GAZETTEER_FILES: dict[str, str] = {
    "MALWARE": "malware.txt",
    "GROUP": "groups.txt",
}

# Upper bound on the scan cost for a malformed gazetteer; the scan normally
# stops earlier, at the first window that is no key prefix
MAX_SPAN_TOKENS = 15

# A one-letter key would match everywhere, and no real name is that short
MIN_KEY_LENGTH = 2


def normalize_surface(text: str) -> str:
    """Lowercase a surface form and remove all whitespace.

    The single definition of normalization in the project: keys and document
    windows must go through it, or the comparison fails silently.
    """
    return "".join(text.split()).lower()


def load_gazetteer_file(path: Path) -> list[str]:
    """Read one surface form per line, skipping blank lines and '#' comments.

    The comment lines hold the provenance header written by
    `build_gazetteers.py`.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Gazetteer not found: {path}. Build it with: "
            "python -m src.baseline.build_gazetteers"
        )

    surfaces: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            surfaces.append(line)
    return surfaces


class GazetteerMatcher:
    """Leftmost-longest dictionary matcher, insensitive to case and spacing."""

    def __init__(
        self,
        entries_by_label: dict[str, list[str]],
        max_span_tokens: int = MAX_SPAN_TOKENS,
    ) -> None:
        self.max_span_tokens = max_span_tokens
        self.entries: dict[str, str] = {}
        self.surfaces_by_key: dict[str, list[str]] = {}
        self.skipped_short: list[str] = []

        for label, surfaces in entries_by_label.items():
            for surface in surfaces:
                key = normalize_surface(surface)
                if len(key) < MIN_KEY_LENGTH:
                    self.skipped_short.append(surface)
                    continue

                previous = self.entries.get(key)
                if previous is not None and previous != label:
                    # A shared key would make the prediction depend on file
                    # order. build_gazetteers resolves collisions, since it
                    # knows which names are canonical and which are aliases.
                    raise ValueError(
                        f"Surface '{surface}' (key '{key}') appears "
                        f"in both {previous} and {label}. The gazetteers "
                        "must be disjoint: rebuild them with "
                        "python -m src.baseline.build_gazetteers"
                    )

                self.entries[key] = label
                bucket = self.surfaces_by_key.setdefault(key, [])
                if surface not in bucket:
                    bucket.append(surface)

        # All key prefixes: the scan stops as soon as the window is no
        # prefix, since no longer window can match
        self._prefixes: set[str] = {
            key[:i] for key in self.entries for i in range(1, len(key) + 1)
        }

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        files: dict[str, str] | None = None,
    ) -> "GazetteerMatcher":
        """Build the matcher from the gazetteer files in a folder."""
        files = files or GAZETTEER_FILES
        entries_by_label = {
            label: load_gazetteer_file(directory / filename)
            for label, filename in files.items()
        }
        return cls(entries_by_label)

    def __len__(self) -> int:
        return len(self.entries)

    def n_keys_by_label(self) -> dict[str, int]:
        """Return the number of distinct keys per class."""
        counts: dict[str, int] = {}
        for label in self.entries.values():
            counts[label] = counts.get(label, 0) + 1
        return counts

    def lookup(self, surface: str) -> str | None:
        """Return the class of a surface form, or None if it is not listed.

        Applied to gold entities it gives the gazetteer coverage, i.e. the
        recall of a perfect matcher, which separates coverage errors from
        matching errors.
        """
        return self.entries.get(normalize_surface(surface))

    def find_spans(self, tokens: list[str]) -> list[EntitySpan]:
        """Find all gazetteer spans in a document; the spans never overlap."""
        normalized = [normalize_surface(t) for t in tokens]
        spans: list[EntitySpan] = []
        n = len(tokens)
        i = 0

        while i < n:
            accumulated = ""
            best_end = -1
            best_label: str | None = None
            limit = min(i + self.max_span_tokens, n)

            for j in range(i, limit):
                if not normalized[j]:
                    # Whitespace-only tokens normalize to "" and would join
                    # their neighbors, so no span may cross them
                    break
                accumulated += normalized[j]
                if accumulated not in self._prefixes:
                    break
                label = self.entries.get(accumulated)
                if label is not None:
                    best_end, best_label = j, label

            if best_label is not None:
                spans.append(
                    EntitySpan(
                        start=i,
                        end=best_end,
                        label=best_label,
                        source=SOURCE_GAZETTEER,
                        text=" ".join(tokens[i : best_end + 1]),
                    )
                )
                i = best_end + 1
            else:
                i += 1

        return spans