"""Create or verify the independent snapshot; never updates an existing manifest."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from protocol import ROOT, UPSTREAM_COMMIT, UPSTREAM_PATHS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    files = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md"))
    for name in ("code", "tests", "upstream"):
        files += [p for p in (ROOT / name).rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def verify():
    manifest = ROOT / "source_manifest.json"
    data = json.loads(manifest.read_text())
    current = inventory()
    if current != data["sha256"]:
        bad = sorted(k for k in current.keys() | data["sha256"].keys()
                     if current.get(k) != data["sha256"].get(k))
        raise ValueError(f"Source snapshot changed: {bad}")
    return digest(manifest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    args = ap.parse_args()
    if args.create:
        validate_upstream()
        payload = {"snapshot_id": "fpp_td3_assignment_1m", "upstream_commit": UPSTREAM_COMMIT,
                   "upstream_paths": UPSTREAM_PATHS,
                   "sha256": inventory()}
        with (ROOT / "source_manifest.json").open("x") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
    print(verify())


def validate_upstream():
    for name, origin in UPSTREAM_PATHS.items():
        folder = ROOT / "upstream" / name
        files = [p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        if not files:
            raise ValueError(f"Missing upstream source {name}")
        for path in files:
            git_path = f"{origin}/{path.relative_to(folder).as_posix()}"
            blob = subprocess.check_output(["git", "show", f"{UPSTREAM_COMMIT}:{git_path}"],
                                           cwd=ROOT.parents[1])
            if digest(path) != hashlib.sha256(blob).hexdigest():
                raise ValueError(f"Copied source differs from pinned Git blob: {git_path}")
    folder = ROOT / "upstream/count_matched"
    record = json.loads((folder / "freeze_manifest.json").read_text())
    if record["production_config_frozen"] is not True or not record["frozen_files_sha256"]:
        raise ValueError("Missing upstream production freeze")
    for name, expected in record["frozen_files_sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Copied source differs from its upstream freeze: {name}")


if __name__ == "__main__":
    main()
