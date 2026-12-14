"""Restore original sibling source layout into a NEW directory, without training."""
import argparse
from pathlib import Path, PurePosixPath
import shutil

from verify_archive import ROOT, load, verify


def source_layout(root):
    files = {}
    manifests = {}
    for entry in load(root / "experiments/index.json")["experiments"]:
        folder = root / "experiments" / entry["directory"]
        provenance = load(folder / "provenance.json")
        original = PurePosixPath(provenance["original_directory"])
        if (len(original.parts) != 2 or original.parts[0] != "experiments_post_review"
                or original.name in {".", ".."}):
            raise ValueError(f"Invalid original execution directory: {original}")
        manifest = provenance.get("source_manifest_sha256")
        if original in manifests and (not manifest or manifests[original] != manifest):
            raise ValueError(f"Incompatible source snapshots for {original}")
        manifests[original] = manifest
        for name, digest in provenance["source_files_sha256"].items():
            relative = PurePosixPath(name)
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid source path: {name}")
            target = original / relative
            if target in files and files[target][1] != digest:
                raise ValueError(f"Conflicting source copies for {target}")
            files[target] = folder / "source" / relative, digest
    return [(source, target) for target, (source, _) in sorted(files.items())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists() or ROOT in dest.parents:
        parser.error("Use a new destination outside this archive; existing paths are never overwritten")
    verify()
    layout = source_layout(ROOT)
    dest.mkdir(parents=True, exist_ok=False)
    for source, relative in layout:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print(f"Sources only: {dest / 'experiments_post_review'}")
    print("No results, gates or environments restored. No training or queue launched.")


if __name__ == "__main__":
    main()
