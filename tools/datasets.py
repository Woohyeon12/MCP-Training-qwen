"""Verify the release and reconstruct the file layout used by the KTL runners."""
import gzip
import hashlib
import json
import os
import tarfile
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

PUBLIC = Path(__file__).resolve().parents[1]
PROJECT = Path("ktl/training/mcp-qlora-search")
BLOCK = 1024 * 1024


def inside(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"Invalid relative path {name!r}")
    parts = name.split("/")
    if any(part in ("", ".", "..", ".git") for part in parts):
        raise ValueError(f"Invalid relative path {name!r}")
    root = root.resolve()
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Path outside release directory {name!r}")
    return path


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def consume(stream, target=None):
    digest = hashlib.sha256()
    length = 0
    while chunk := stream.read(BLOCK):
        digest.update(chunk)
        length += len(chunk)
        if target is not None:
            target.write(chunk)
    return digest.hexdigest(), length


def transfer(stream, target, expected=None):
    """Publish an entire verified file atomically. Repeated restores may reuse identical bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as dest:
        temporary = Path(dest.name)
    try:
        with temporary.open("wb") as out:
            fingerprint = consume(stream, out)
        if expected is not None and fingerprint != expected:
            raise ValueError(f"Original checksum mismatch for {target.name}")
        try:
            if os.name == "nt":
                os.rename(temporary, target)
            else:
                os.link(temporary, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file() or sha(target) != fingerprint[0]:
                raise FileExistsError(f"Existing file differs: {target}")
    finally:
        temporary.unlink(missing_ok=True)


def layout():
    return json.loads((PUBLIC / "tools/runtime.json").read_bytes())


def destination(work, name):
    group, rel = name.split("/", 1)
    roots = {"work": work, "project": work / PROJECT, "views": work / "release-views",
             "receipts": work / "release-receipts"}
    if group not in roots:
        raise ValueError(f"Unknown layout prefix {group!r}")
    return inside(roots[group], rel)


def read_manifest(package):
    manifest = json.loads((package / "MANIFEST.json").read_bytes())
    if manifest.get("schema") not in (1, 2) or not manifest.get("files"):
        raise ValueError("Unsupported or empty release")
    rows = manifest["files"]
    archives = manifest.get("archives", {})
    expected_members = {}
    locations = {}
    targets = set()
    for row in rows:
        inside(package, row["path"])
        if row["encoding"] not in ("identity", "gzip"):
            raise ValueError("Unknown encoding")
        paths = [row[k] for k in ("restore", "extract") if k in row]
        if len(paths) != 1 or paths[0] in targets:
            raise ValueError("Repeated or ambiguous restore destination")
        targets.add(paths[0])
        destination(package, paths[0])
        member = row.get("member")
        if member is not None:
            inside(package, member)
            if row["path"] not in archives:
                raise ValueError("Unlisted support archive")
            expected_members.setdefault(row["path"], set()).add(member)
        loc = (row["path"], member)
        signs = (row["stored_sha256"], row["stored_bytes"])
        if locations.setdefault(loc, signs) != signs:
            raise ValueError("Conflicting records for the same stored bytes")
    if set(expected_members) != set(archives):
        raise ValueError("Unreferenced support archive")
    for rel, members in expected_members.items():
        archive = inside(package, rel)
        if sha(archive) != archives[rel]:
            raise ValueError(f"Archive checksum mismatch: {rel}")
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist()) != len(members) or set(z.namelist()) != members:
                raise ValueError(f"Archive membership mismatch: {rel}")
    return rows


@contextmanager
def stored(package, row):
    file = inside(package, row["path"])
    if "member" in row:
        with zipfile.ZipFile(file) as z, z.open(row["member"]) as src:
            yield src
    else:
        with file.open("rb") as src:
            yield src


@contextmanager
def original(package, row):
    with stored(package, row) as stream:
        if row["encoding"] == "identity":
            yield stream
        else:
            with gzip.GzipFile(fileobj=stream) as src:
                yield src


def check_public():
    """Verify code, stage bindings and the public catalogue without training data."""
    spec = layout()
    if not spec["sources"] or not spec["stages"]:
        raise ValueError("The published runtime layout is empty")
    with tempfile.TemporaryDirectory(prefix="mcp-check-") as folder:
        work = Path(folder)
        targets = {}
        for name, mappings in spec["sources"].items():
            source = inside(PUBLIC, name)
            if not source.is_file() or not isinstance(mappings, list) or not mappings:
                raise ValueError(f"Missing source or destinations: {name}")
            if name.endswith(".py"):
                compile(source.read_bytes(), name, "exec")
            for native in mappings:
                path = destination(work, native)
                if path in targets:
                    raise ValueError(f"Duplicate native destination: {native}")
                targets[path] = source
        for stage, binding in spec["stages"].items():
            entry = binding["entry"] if isinstance(binding, dict) else binding
            if destination(work, entry) not in targets:
                raise ValueError(f"Unmapped stage: {stage}")
        catalogue = inside(PUBLIC, spec["scoring_catalog"])
        if not json.loads(catalogue.read_bytes()):
            raise ValueError("Empty scoring catalogue")
        materialize_code(work, set())
        for target, source in targets.items():
            if sha(target) != sha(source):
                raise ValueError(f"Runtime copy differs: {source.name}")
    return {
        "sources": len(spec["sources"]),
        "verified_copies": len(targets),
        "stages": sorted(spec["stages"]),
    }


def materialize_code(work, owned):
    for name, destinations in layout()["sources"].items():
        for native in destinations:
            if native not in owned:
                with inside(PUBLIC, name).open("rb") as source:
                    transfer(source, destination(work, native))


def restore_episodes(package, row, work):
    seen = set()
    with stored(package, row) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for item in archive:
            name = item.name
            if not item.isfile() or PurePosixPath(name).name != name or not name.endswith(".json") or name in seen:
                raise ValueError(f"Unexpected episode member in {row['path']}")
            seen.add(name)
            if work is not None:
                with archive.extractfile(item) as src:
                    transfer(src, inside(destination(work, row["extract"]), name))
    if len(seen) != row["members"]:
        raise ValueError(f"Incomplete episode bundle: {row['path']}")


def finish_layout(work):
    ref = work / PROJECT / "runs/search-01/provenance/policy1500"
    for rel, checksum in json.loads((ref / "manifest.json").read_bytes())["files"].items():
        src = inside(work, rel)
        with src.open("rb") as stream:
            transfer(stream, inside(ref / "files", rel), (checksum, src.stat().st_size))
    for name in ("test_private.jsonl", "test_questions.jsonl", "inference_inputs.jsonl"):
        src = work / "mcp-diverse-test-500-20261105" / name
        with src.open("rb") as stream:
            transfer(stream, work / PROJECT.parent / src.parent.name / name)


def verify(package, work=None):
    package = package.resolve()
    if work is not None:
        work = work.resolve()
        if any(work.is_relative_to(p) or p.is_relative_to(work) for p in (PUBLIC, package)):
            raise ValueError("Choose a separate work directory outside both checkouts")
    rows = read_manifest(package)
    if work is not None:
        materialize_code(work, {r.get("restore") for r in rows})
    verified = set()
    for row in rows:
        key = (row["path"], row.get("member"))
        if key not in verified:
            with stored(package, row) as stream:
                if consume(stream) != (row["stored_sha256"], row["stored_bytes"]):
                    raise ValueError(f"Stored checksum mismatch: {row['path']}")
            verified.add(key)
        expected = row["sha256"], row["bytes"]
        with original(package, row) as src:
            if work is not None and "restore" in row:
                transfer(src, destination(work, row["restore"]), expected)
            elif consume(src) != expected:
                raise ValueError(f"Original checksum mismatch: {row['path']}")
        if "extract" in row:
            restore_episodes(package, row, work)
    if work is not None:
        finish_layout(work)
    return {"records": len(rows), "distinct_storage_objects": len(verified)}
