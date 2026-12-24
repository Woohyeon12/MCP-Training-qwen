"""Install one read-only source release, independently of data, workers and running jobs."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

ALLOWED = re.compile(
    r"(?:pipeline|settings)\.py"
    r"|(?:chat/remote|core|serving|tools|training|evaluation|generation)/[a-z_]+\.py"
    r"|config/(?:model|tools|execution|training|evaluation)\.json"
    r"|prompts/(?:[a-z_]+/)*[a-z_]+\.txt"
)
REQUIRED = {
    "chat/remote/live_stdio.py",
    "chat/remote/live_mcp.py",
    "settings.py",
    "pipeline.py",
    "training/status.py",
    "config/model.json",
}


def parse_manifest(text, identity):
    if sha256(text.encode()).hexdigest() != identity:
        raise ValueError("Manifest changed")
    expected = {}
    for line in text.splitlines():
        digest, _, name = line.partition("  ")
        if not re.fullmatch("[0-9a-f]{64}", digest) or not ALLOWED.fullmatch(name) or name in expected:
            raise ValueError("Invalid release entry")
        expected[name] = digest
    if not REQUIRED <= expected.keys():
        raise ValueError("Incomplete release")
    return expected


def verify(folder, identity):
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Invalid release directory")
    entries = set()
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected link")
        if not path.is_dir():
            entries.add(path.relative_to(folder).as_posix())
    expected = parse_manifest((folder / "SHA256SUMS").read_bytes().decode(), identity)
    if entries != set(expected) | {"SHA256SUMS"}:
        raise ValueError("Unexpected release contents")
    for name, digest in expected.items():
        source = (folder / name).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError(f"File mismatch: {name}")
        if name.endswith(".py"):
            compile(source, name, "exec")
        elif name.endswith(".json"):
            json.loads(source)


def install(target, package):
    manifest, files = package["manifest"], package["files"]
    if parse_manifest(manifest, package["id"]).keys() != files.keys():
        raise ValueError("Unexpected source list")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)
        for name, source in files.items():
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            (stage / name).write_bytes(source.encode())
        (stage / "SHA256SUMS").write_bytes(manifest.encode())
        verify(stage, package["id"])
        stage.rename(target)


def publish(service, package, action):
    identity = package["id"]
    if not re.fullmatch("[a-f0-9]{64}", identity) or action not in {"deploy", "verify", "activate"}:
        raise ValueError("Invalid release ID or action")
    folder = service / "releases" / identity
    link = service / "mcp-current"
    if folder.parent.is_symlink() or folder.is_symlink():
        raise ValueError("Invalid release path")
    if action == "deploy" and not folder.exists():
        install(folder, package)
    else:
        verify(folder, identity)
    if action == "activate":
        if link.is_symlink():
            if not re.fullmatch("releases/[a-f0-9]{64}", link.readlink().as_posix()):
                raise ValueError("Unmanaged operations link")
        elif link.exists():
            raise ValueError("Refusing to replace an existing directory")
        with TemporaryDirectory(dir=service) as tmp:
            stage = Path(tmp) / "current"
            stage.symlink_to(folder.relative_to(service))
            stage.replace(link)
    return "active" if link.resolve() == folder else "staged"


if __name__ == "__main__":
    package = json.load(sys.stdin)
    print(package["id"], publish(Path(sys.argv[1]).resolve(), package, sys.argv[2]))
