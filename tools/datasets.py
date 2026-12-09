"""Verify private release objects and rebuild the read-only inputs in an empty work directory."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

PROJECT = Path("ktl/training/mcp-qlora-search")
PUBLIC = Path(__file__).resolve().parents[1]
BLOCK = 1024 * 1024


def inside(root, name):
    parts = PurePosixPath(name)
    if parts.is_absolute() or not parts.parts or any(
        part in ("", ".", "..", ".git") or "\\" in part or ":" in part for part in parts.parts
    ):
        raise ValueError(f"Invalid relative path {name!r}")
    root = root.resolve()
    path = root.joinpath(*parts.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Path outside release directory {name!r}")
    return path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_verified(stream, sink=None):
    h = hashlib.sha256()
    n = 0
    while chunk := stream.read(BLOCK):
        h.update(chunk)
        n += len(chunk)
        if sink is not None:
            sink.write(chunk)
    return h.hexdigest(), n


def transfer(stream, target, expected=None):
    """Reuse identical outputs and reject conflicting files, including on concurrent restores."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with temporary.open("wb") as dest:
            digest, size = read_verified(stream, dest)
        if expected is not None and (digest, size) != expected:
            raise ValueError(f"Original checksum mismatch for {target.name}")
        try:
            if os.name == "nt":
                # Windows rename is no-replace and also works on volumes that disallow hard links.
                os.rename(temporary, target)
            else:
                os.link(temporary, target)
        except FileExistsError:
            if sha(target) != digest:
                raise FileExistsError(f"A different file already exists at {target}")
    finally:
        temporary.unlink(missing_ok=True)


def read_manifest(package):
    manifest = json.loads((package / "MANIFEST.json").read_bytes())
    if manifest["schema"] != 1:
        raise ValueError("Unsupported data release")
    entries = manifest["files"]
    if len({row["path"] for row in entries}) != len(entries):
        raise ValueError("Duplicate archive entries")
    return entries


def destination(work, name):
    group, rel = name.split("/", 1)
    roots = {"work": work, "project": work / PROJECT, "views": work / "release-views",
             "receipts": work / "release-receipts"}
    return inside(roots[group], rel)


def materialize_code(work, owned):
    parents = ("src", "ops", "refinement", "config", "tests", "upstream", "results", "support")
    for group in parents:
        for file in sorted((PUBLIC / group).rglob("*")):
            if not file.is_file() or file.suffix not in (".py", ".json"):
                continue
            rel = file.relative_to(PUBLIC)
            dest = "work/" + rel.relative_to("upstream").as_posix() if group == "upstream" else "project/" + rel.as_posix()
            if dest in owned:
                continue
            with file.open("rb") as stream:
                transfer(stream, destination(work, dest))
    with (PUBLIC / "support/ktl_train.py").open("rb") as stream:
        transfer(stream, work / PROJECT / "runs/search-01/provenance/ktl_train.py")


def restore_bundle(file, work, row):
    parent = destination(work, row["extract"])
    number = 0
    with tarfile.open(file, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or "/" in member.name or not member.name.endswith(".json"):
                raise ValueError(f"Invalid member in {row['path']}")
            with archive.extractfile(member) as stream:
                transfer(stream, inside(parent, member.name))
            number += 1
    if number != row["members"]:
        raise ValueError(f"Incorrect member count in {row['path']}")


def finish_layout(work):
    ref = work / PROJECT / "runs/search-01/provenance/policy1500"
    files = json.loads((ref / "manifest.json").read_bytes())["files"]
    for rel, expected in files.items():
        src = inside(work, rel)
        with src.open("rb") as stream:
            transfer(stream, inside(ref / "files", rel), (expected, src.stat().st_size))
    # The historical review builder looks up its 500-case inputs relative to its project.
    for name in ("test_private.jsonl", "test_questions.jsonl", "inference_inputs.jsonl"):
        src = work / "mcp-diverse-test-500-20261105" / name
        with src.open("rb") as stream:
            transfer(stream, work / PROJECT.parent / "mcp-diverse-test-500-20261105" / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("verify", "restore"))
    ap.add_argument("--data", type=Path, required=True, help="Private checkout containing MANIFEST.json")
    ap.add_argument("--work", type=Path, help="Destination mirroring swh_works")
    args = ap.parse_args()
    if (args.action == "restore") != bool(args.work):
        ap.error("--work is required for restore and is unused for verify")
    package = args.data.resolve()
    work = args.work.resolve() if args.work else None
    if work and (work.is_relative_to(package) or work.is_relative_to(PUBLIC) or package.is_relative_to(work) or PUBLIC.is_relative_to(work)):
        ap.error("Choose a separate work directory outside both checkouts")
    rows = read_manifest(package)
    if work:
        materialize_code(work, {row.get("restore") for row in rows})
    for row in rows:
        file = inside(package, row["path"])
        if file.stat().st_size != row["stored_bytes"] or sha(file) != row["stored_sha256"]:
            raise ValueError(f"Stored checksum mismatch for {row['path']}")
        expected = row["sha256"], row["bytes"]
        opener = gzip.open if row["encoding"] == "gzip" else open
        with opener(file, "rb") as src:
            if work and "restore" in row:
                transfer(src, destination(work, row["restore"]), expected)
            elif read_verified(src) != expected:
                raise ValueError(f"Original checksum mismatch for {row['path']}")
        if work and "extract" in row:
            restore_bundle(file, work, row)
    if work:
        finish_layout(work)
    print(f"{args.action}: {len(rows)} verified files")


if __name__ == "__main__":
    main()
