"""Build the MALWARE and GROUP gazetteers from MITRE ATT&CK (`mitre/cti`).

STIX `malware` objects (name + `x_mitre_aliases`) feed MALWARE and
`intrusion-set` objects (name + `aliases`) feed GROUP. ATT&CK `tool` objects
are left out, since the dataset annotates TOOL as a separate class remapped
to 'O'; revoked and deprecated objects are skipped. Aliases matter most for
GROUP, whose names vary by vendor (APT29, Cozy Bear, Nobelium). A surface
form found in both classes goes to the class where it is the canonical name;
if that is undecidable, it is excluded from both. The rule uses the source
only, never the dataset annotations.

ATT&CK keeps changing, so provenance.json records commit, date and bundle
hashes, and `--ref <sha>` rebuilds the same files. The .txt files are versioned.

Usage:
    python -m src.baseline.build_gazetteers
    python -m src.baseline.build_gazetteers --ref <sha recorded in provenance.json>
"""
import argparse
import hashlib
import json
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from src.baseline.gazetteer import GAZETTEER_FILES, normalize_surface
from src.utils.paths import GAZETTEERS_DIR


REPOSITORY = "mitre/cti"
RAW_URL_TEMPLATE = "https://raw.githubusercontent.com/{repo}/{ref}/{domain}/{domain}.json"
COMMIT_API_TEMPLATE = "https://api.github.com/repos/{repo}/commits/{ref}"

AVAILABLE_DOMAINS = ("enterprise-attack", "mobile-attack", "ics-attack")

# The dataset's CTI reports cover traditional IT, i.e. the enterprise domain;
# mobile and ICS would add names absent from the corpus
DEFAULT_DOMAINS = ("enterprise-attack",)

# The two STIX types store aliases under different field names
CLASS_TO_STIX_TYPE = {"MALWARE": "malware", "GROUP": "intrusion-set"}
ALIAS_FIELD = {"malware": "x_mitre_aliases", "intrusion-set": "aliases"}


def _http_get(url: str, timeout: int = 180) -> bytes:
    """Send a GET request with an explicit User-Agent, which GitHub requires."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "progetto-nlp-gazetteer-builder"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def resolve_ref(ref: str) -> dict:
    """Resolve a git ref (branch or sha) to a commit through the GitHub API.

    Pins what a moving branch pointed to. If the API fails (no network, rate
    limit) the build goes on and the error is recorded in the provenance.
    """
    url = COMMIT_API_TEMPLATE.format(repo=REPOSITORY, ref=ref)
    try:
        payload = json.loads(_http_get(url, timeout=30).decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError) as error:
        return {
            "requested_ref": ref,
            "sha": None,
            "committed_at": None,
            "api_url": url,
            "resolution_error": f"{type(error).__name__}: {error}",
        }

    return {
        "requested_ref": ref,
        "sha": payload.get("sha"),
        "committed_at": payload.get("commit", {}).get("committer", {}).get("date"),
        "api_url": url,
        "resolution_error": None,
    }


def _attack_id(obj: dict) -> str | None:
    """Return the ATT&CK id (e.g. S0154, G0016) from external_references."""
    for reference in obj.get("external_references", []) or []:
        if reference.get("source_name") == "mitre-attack":
            return reference.get("external_id")
    return None


def _collection_info(bundle: dict) -> dict:
    """Return the ATT&CK collection name and version declared in the bundle.

    The version (e.g. "16.1") is the public release to cite; not every bundle
    declares it, so the fields may be None.
    """
    for obj in bundle.get("objects", []):
        if obj.get("type") == "x-mitre-collection":
            return {
                "name": obj.get("name"),
                "version": obj.get("x_mitre_version"),
                "modified": obj.get("modified"),
            }
    return {"name": None, "version": None, "modified": None}


def extract_records(bundle: dict, stix_type: str) -> list[dict]:
    """Extract canonical name, aliases and ATT&CK id for one STIX type.

    Skips revoked, deprecated and unnamed objects.
    """
    records: list[dict] = []
    for obj in bundle.get("objects", []):
        if obj.get("type") != stix_type:
            continue
        if obj.get("revoked") is True or obj.get("x_mitre_deprecated") is True:
            continue

        name = (obj.get("name") or "").strip()
        if not name:
            continue

        raw_aliases = obj.get(ALIAS_FIELD[stix_type]) or []
        aliases = [a.strip() for a in raw_aliases if a and a.strip()]

        records.append(
            {
                "stix_id": obj.get("id"),
                "attack_id": _attack_id(obj),
                "name": name,
                # ATT&CK usually repeats the canonical name among the aliases;
                # resolve_collisions needs the two kept apart
                "aliases": [a for a in aliases if a != name],
            }
        )
    return records


def collect_keys(records: list[dict]) -> dict[str, dict]:
    """Group a class's surface forms by normalized key.

    Each key keeps its original surfaces, whether any of them is a canonical
    name (for collision resolution) and the ATT&CK ids it comes from.
    """
    keys: dict[str, dict] = {}

    def _add(surface: str, canonical: bool, attack_id: str | None) -> None:
        key = normalize_surface(surface)
        if not key:
            return
        entry = keys.setdefault(
            key, {"surfaces": set(), "canonical": False, "attack_ids": set()}
        )
        entry["surfaces"].add(surface)
        entry["canonical"] = entry["canonical"] or canonical
        if attack_id:
            entry["attack_ids"].add(attack_id)

    for record in records:
        _add(record["name"], canonical=True, attack_id=record["attack_id"])
        for alias in record["aliases"]:
            _add(alias, canonical=False, attack_id=record["attack_id"])

    return keys


def resolve_collisions(
    keys_by_class: dict[str, dict[str, dict]],
) -> dict:
    """Apply "canonical beats alias" to keys found in both classes, in place.

    Returns:
        A summary of resolved and excluded keys, saved in `provenance.json`:
        the excluded keys are known names the gazetteer gives up.
    """
    malware_keys = keys_by_class["MALWARE"]
    group_keys = keys_by_class["GROUP"]
    shared = sorted(set(malware_keys) & set(group_keys))

    resolved: list[dict] = []
    excluded: list[dict] = []

    for key in shared:
        malware_entry = malware_keys[key]
        group_entry = group_keys[key]

        if malware_entry["canonical"] and not group_entry["canonical"]:
            winner = "MALWARE"
        elif group_entry["canonical"] and not malware_entry["canonical"]:
            winner = "GROUP"
        else:
            winner = None

        record = {
            "key": key,
            "surfaces": sorted(malware_entry["surfaces"] | group_entry["surfaces"]),
            "malware_is_canonical": malware_entry["canonical"],
            "malware_attack_ids": sorted(malware_entry["attack_ids"]),
            "group_is_canonical": group_entry["canonical"],
            "group_attack_ids": sorted(group_entry["attack_ids"]),
            "winner": winner,
        }

        if winner == "MALWARE":
            del group_keys[key]
            resolved.append(record)
        elif winner == "GROUP":
            del malware_keys[key]
            resolved.append(record)
        else:
            del malware_keys[key]
            del group_keys[key]
            excluded.append(record)

    return {
        "policy": (
            "A surface form found in both classes is assigned to the class "
            "where it is the canonical name, if that holds for one class only. "
            "If it is canonical in both or an alias in both, it is excluded "
            "from both gazetteers: without context a matcher cannot "
            "disambiguate it, and picking one at random would add a systematic "
            "error. The rule uses only information from the source and never "
            "looks at the dataset annotations."
        ),
        "n_keys_in_both": len(shared),
        "n_resolved_by_canonical": len(resolved),
        "n_excluded_ambiguous": len(excluded),
        "resolved_by_canonical": resolved,
        "excluded_ambiguous": excluded,
    }


def _write_gazetteer_file(
    path: Path,
    class_name: str,
    keys: dict[str, dict],
    provenance_header: list[str],
) -> int:
    """Write a gazetteer file with its provenance header; return the surface count."""
    surfaces = sorted(
        {s for entry in keys.values() for s in entry["surfaces"]},
        key=lambda s: (s.lower(), s),
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Gazetteer {class_name}: canonical names and aliases.\n")
        for line in provenance_header:
            f.write(f"# {line}\n")
        f.write(
            "# One surface form per line. Matching ignores case and "
            "whitespace;\n# word boundaries are respected "
            "(matches cover whole windows of words).\n"
        )
        f.write(f"# Surface forms: {len(surfaces)}, normalized keys: {len(keys)}\n")
        for surface in surfaces:
            f.write(f"{surface}\n")
    return len(surfaces)


def _write_ambiguous_file(path: Path, collisions: dict) -> None:
    """Write the surface forms excluded as ambiguous.

    Reference only, never read by the code: it lists the known names the
    baseline cannot predict.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Surface forms listed both as malware and as groups in ATT&CK\n")
        f.write("# and excluded from both gazetteers because they cannot be told\n")
        f.write("# apart without context (canonical in both classes, or an alias\n")
        f.write("# in both). See provenance.json for the full rule.\n")
        f.write("#\n")
        f.write("# format: <surface> <TAB> <ATT&CK malware id> <TAB> <ATT&CK group id>\n")
        for record in collisions["excluded_ambiguous"]:
            malware_ids = ",".join(record["malware_attack_ids"]) or "-"
            group_ids = ",".join(record["group_attack_ids"]) or "-"
            for surface in record["surfaces"]:
                f.write(f"{surface}\t{malware_ids}\t{group_ids}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ref",
        default="master",
        help="Branch or commit sha of the mitre/cti repository to download. "
        "Pass the sha recorded in provenance.json to rebuild "
        "gazetteers identical to an earlier version.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=list(DEFAULT_DOMAINS),
        choices=list(AVAILABLE_DOMAINS),
        help="ATT&CK domains to include.",
    )
    parser.add_argument(
        "--from-file",
        type=Path,
        default=None,
        help="Build from a STIX bundle already on disk instead of "
        "downloading it. Allowed with a single domain only.",
    )
    parser.add_argument("--output-dir", type=Path, default=GAZETTEERS_DIR)
    args = parser.parse_args()

    if args.from_file and len(args.domains) != 1:
        parser.error("--from-file needs exactly one --domains value.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()

    # --- Bundle download ---------------------------------------------------
    commit = (
        {"requested_ref": "n/a (--from-file)", "sha": None, "committed_at": None,
         "api_url": None, "resolution_error": None}
        if args.from_file
        else resolve_ref(args.ref)
    )
    if commit["sha"]:
        print(f"Resolved commit: {commit['sha']} ({commit['committed_at']})")
    elif commit["resolution_error"]:
        print(f"[note] commit not resolved: {commit['resolution_error']}")

    sources: dict[str, dict] = {}
    bundles: dict[str, dict] = {}

    for domain in args.domains:
        if args.from_file:
            raw = args.from_file.read_bytes()
            origin = str(args.from_file)
        else:
            # Download the resolved commit, not the branch, which may move
            # between resolution and download
            ref = commit["sha"] or args.ref
            origin = RAW_URL_TEMPLATE.format(repo=REPOSITORY, ref=ref, domain=domain)
            print(f"Downloading {domain} from {origin}")
            raw = _http_get(origin)

        sources[domain] = {
            "origin": origin,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        bundles[domain] = json.loads(raw.decode("utf-8"))
        sources[domain]["bundle_id"] = bundles[domain].get("id")
        sources[domain]["spec_version"] = bundles[domain].get("spec_version")
        sources[domain]["attack_collection"] = _collection_info(bundles[domain])
        print(
            f"  {domain}: {len(raw) / 1e6:.1f} MB, "
            f"{len(bundles[domain].get('objects', []))} STIX objects, "
            f"collection {sources[domain]['attack_collection']['version']}"
        )

    # --- Extraction --------------------------------------------------------
    records_by_class: dict[str, list[dict]] = {"MALWARE": [], "GROUP": []}
    for class_name, stix_type in CLASS_TO_STIX_TYPE.items():
        for domain in args.domains:
            records_by_class[class_name].extend(
                extract_records(bundles[domain], stix_type)
            )

    keys_by_class = {
        class_name: collect_keys(records)
        for class_name, records in records_by_class.items()
    }
    n_keys_before = {c: len(k) for c, k in keys_by_class.items()}

    collisions = resolve_collisions(keys_by_class)
    print(
        f"\nCollisions between the two classes: {collisions['n_keys_in_both']} keys "
        f"({collisions['n_resolved_by_canonical']} resolved by canonical name, "
        f"{collisions['n_excluded_ambiguous']} excluded from both)"
    )
    for record in collisions["excluded_ambiguous"][:10]:
        print(f"  excluded: {', '.join(record['surfaces'])}")

    # --- Writing -----------------------------------------------------------
    header = [
        f"Source: MITRE ATT&CK, repository https://github.com/{REPOSITORY}",
        f"Domains: {', '.join(args.domains)}",
        f"Commit: {commit['sha'] or 'unresolved'} ({commit['committed_at'] or 'unknown date'})",
        f"Generated on: {started_at.isoformat(timespec='seconds')}",
        "Revoked and deprecated objects excluded. ATT&CK 'tool' objects are "
        "not included among the malware.",
        "Full provenance and criteria: data/gazetteers/provenance.json",
    ]

    written: dict[str, int] = {}
    for class_name, filename in GAZETTEER_FILES.items():
        path = args.output_dir / filename
        written[class_name] = _write_gazetteer_file(
            path, class_name, keys_by_class[class_name], header
        )
        print(
            f"  {path}: {written[class_name]} surface forms, "
            f"{len(keys_by_class[class_name])} normalized keys"
        )

    ambiguous_path = args.output_dir / "ambiguous_excluded.txt"
    _write_ambiguous_file(ambiguous_path, collisions)
    print(f"  {ambiguous_path}: {collisions['n_excluded_ambiguous']} excluded keys")

    rebuild_command = (
        f"python -m src.baseline.build_gazetteers --ref {commit['sha']} "
        f"--domains {' '.join(args.domains)}"
        if commit["sha"]
        else "python -m src.baseline.build_gazetteers  # commit not resolved: "
        "an identical rebuild is not guaranteed"
    )

    provenance = {
        "generated_at": started_at.isoformat(),
        "script": "src.baseline.build_gazetteers",
        "repository": f"https://github.com/{REPOSITORY}",
        "commit": commit,
        "domains": args.domains,
        "sources": sources,
        "extraction": {
            "class_to_stix_type": CLASS_TO_STIX_TYPE,
            "alias_fields": ALIAS_FIELD,
            "filters": [
                "type='tool' excluded from the MALWARE gazetteer: ATT&CK keeps "
                "malware and tools apart, and the dataset annotates TOOL as a "
                "separate class that the project remaps to 'O'. Including them "
                "would produce systematic false positives.",
                "objects with revoked=true excluded",
                "objects with x_mitre_deprecated=true excluded",
                "all aliases included besides the canonical name",
            ],
        },
        "collisions": collisions,
        "counts": {
            "source_objects": {
                c: len(r) for c, r in records_by_class.items()
            },
            "keys_before_collision_resolution": n_keys_before,
            "keys_after_collision_resolution": {
                c: len(k) for c, k in keys_by_class.items()
            },
            "surface_forms_written": written,
        },
        "files": {
            c: str(args.output_dir / f) for c, f in GAZETTEER_FILES.items()
        }
        | {"ambiguous_excluded": str(ambiguous_path)},
        "reproducibility": {
            "note": (
                "ATT&CK is updated continuously: rebuilding the gazetteers "
                "from the repository tip at another time gives different "
                "dictionaries and therefore different metrics. The command "
                "below rebuilds exactly these files. The .txt files are "
                "versioned in the repository anyway, which is the definitive "
                "freeze."
            ),
            "rebuild_command": rebuild_command,
        },
    }

    provenance_path = args.output_dir / "provenance.json"
    with open(provenance_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)
    print(f"\nProvenance saved to {provenance_path}")
    print(f"Command for an identical rebuild:\n  {rebuild_command}")


if __name__ == "__main__":
    main()