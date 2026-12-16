"""Materialize immutable upstream copies and two guarded training hook insertions."""

import argparse
import ast
import json
import subprocess

from protocol import DRAWER, FPP, MAIN, ORDER, REPO, ROOT, inventory, read_json, sha, write_json


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def is_named(node, kind, name):
    return isinstance(node, kind) and node.name == name


def uses(node, module, name):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == module and node.func.attr == name)


def insert_lines(source, patches):
    lines = source.splitlines(keepends=True)
    for after, addition in sorted(patches, reverse=True):
        lines[after:after] = [addition]
    result = "".join(lines)
    ast.parse(result)
    return result


def patch_agent(source, backbone):
    cls, = (node for node in ast.parse(source).body if is_named(node, ast.ClassDef, backbone.upper() + "Agent"))
    update, = (node for node in cls.body if is_named(node, ast.FunctionDef, "update"))
    if update.args.kwonlyargs or update.args.kwarg or [x.arg for x in update.args.args][-2:] != ["omega_critic", "omega_actor"]:
        raise ValueError("Unrecognized native update signature")
    loss, = (node for node in update.body if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "critic_loss" for t in node.targets))
    loss_names = {n.id for n in ast.walk(loss.value) if isinstance(n, ast.Name)}
    if "omega_critic" not in loss_names:
        raise ValueError("Native loss no longer uses critic weights")
    if backbone == "ddpg" and {"q", "target"} <= loss_names:
        residuals = "q - target"
    elif backbone == "ddpg" and "td_error" in loss_names:
        residuals = "td_error"
    elif backbone != "ddpg" and {"td1", "td2"} <= loss_names:
        residuals = "td1, td2"
    elif backbone == "td3" and {"td_error1", "td_error2"} <= loss_names:
        residuals = "td_error1, td_error2"
    else:
        raise ValueError("Native residuals not recognized")
    return insert_lines(source, [
        (update.args.args[-1].end_lineno, "        *,\n        assignment=None,\n"),
        (loss.lineno - 1, f"        if assignment is not None:\n            omega_critic = assignment(omega_critic, {residuals})\n"),
        (loss.end_lineno, "        if assignment is not None and not torch.isfinite(critic_loss.detach()):\n"
                          "            raise FloatingPointError(\"Non-finite critic loss\")\n"),
    ])


def patch_trainer(source):
    run, = (node for node in ast.parse(source).body if is_named(node, ast.FunctionDef, "run_training"))
    signature = "def run_training(config: LiteConfig, repo_root: Path) -> Path:"
    if source.splitlines()[run.lineno - 1] != signature:
        raise ValueError("Unrecognized native trainer signature")
    statement, = (node for node in ast.walk(run) if isinstance(node, ast.Assign) and uses(node.value, "agent", "update"))
    update = statement.value
    if [kw.arg for kw in update.keywords][-2:] != ["omega_critic", "omega_actor"]:
        raise ValueError("Native loss call changed")
    indentation = " " * statement.col_offset
    keyword_indent = " " * update.keywords[-1].col_offset
    updated = signature.replace("Path) ->", "Path, *, assignment=None) ->")
    return insert_lines(source.replace(signature, updated), [
        (update.keywords[-1].end_lineno,
         keyword_indent + "assignment=assignment.for_batch(wb) if assignment is not None else None,\n"),
        (update.end_lineno, indentation + "if assignment is not None:\n"
         + indentation + "    assignment.after_update(update)\n"),
    ])


def read_fpp(cell):
    variant = FPP[cell]
    base = f"experiment_FPP/{variant}"
    package = f"{base}/code/src/metacog_lite_v0/"
    result = f"experiment_FPP/runs/{variant}/fetch_pick_and_place_{variant}_s1_1000000_ls512"
    tree = git("ls-tree", "-r", "--name-only", MAIN, "--", package).decode().splitlines()
    sources = {p[len(package):]: git("show", f"{MAIN}:{p}") for p in tree if p.endswith(".py")}
    config = git("show", f"{MAIN}:{result}/config.json")
    geometry = git("show", f"{MAIN}:{result}/env_snapshot.json")
    launcher = json.loads(git("show", f"{MAIN}:{base}/config.json"))
    flags = {key: launcher[key] for key in ("numba_support_scan", "support_predicate_early_exit",
                                           "support_diagnostic_audit_interval")}
    return sources, config, geometry, flags, {"commit": MAIN, "package": package, "reference": result}


def read_drawer(cell):
    prior, arm = DRAWER[cell]
    root = ROOT.parent / prior
    path = f"sources/{arm}/code/src/metacog_lite_v0/"
    manifest = read_json(root / "snapshot_manifest.json")
    entries = {name: digest for name, digest in manifest.items() if name.startswith(path) and name.endswith(".py")}
    if not entries:
        raise ValueError(f"No frozen inputs for {cell}")
    sources = {}
    for name, expected in entries.items():
        file = root / name
        if sha(file) != expected:
            raise ValueError(f"Upstream file differs from its frozen hash: {file}")
        sources[name[len(path):]] = file.read_bytes()
    if cell.endswith("_sac"):
        result = "references/saber/seed_1"
        for name in ("config.json", "env_snapshot.json"):
            if sha(root / result / name) != manifest[f"{result}/{name}"]:
                raise ValueError(f"Changed SAC reference: {cell}/{name}")
    else:
        result = "outputs/production/saber/seed_06"
        if read_json(root / result / "summary.json")["total_steps"] != 2_000_000:
            raise ValueError(f"Incomplete historical configuration reference: {cell}")
    return (sources, (root / result / "config.json").read_bytes(), (root / result / "env_snapshot.json").read_bytes(),
            {}, {"experiment": prior, "package": path, "reference": result,
                 "prior_manifest_sha256": sha(root / "snapshot_manifest.json")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reseal-draft", action="store_true")
    args = parser.parse_args()
    if args.reseal_draft:
        file = ROOT / "source_manifest.json"
        outputs = ROOT / "outputs"
        if (outputs / "queue_state.json").exists() or any(outputs.glob("*/production")):
            raise ValueError("Cannot reseal a scheduled or started snapshot")
        old, current = read_json(file)["sha256"], inventory()
        if {k: v for k, v in old.items() if k.startswith("frozen/")} != {
                k: v for k, v in current.items() if k.startswith("frozen/")}:
            raise ValueError("Cannot reseal changed native source")
        archive = ROOT / "draft_manifests"
        archive.mkdir(exist_ok=True)
        (archive / (sha(file) + ".json")).write_bytes(file.read_bytes())
        write_json(file, {"sha256": current})
        return
    snapshot = {}
    for cell in ORDER:
        print(f"Reading native snapshot for {cell}", flush=True)
        sources, config, geometry, flags, origin = read_fpp(cell) if cell in FPP else read_drawer(cell)
        live = sources | {
            "agent.py": patch_agent(sources["agent.py"].decode(), cell.rsplit("_", 1)[-1]).encode(),
            "trainer.py": patch_trainer(sources["trainer.py"].decode()).encode(),
        }
        snapshot[cell] = (sources, live, config, geometry, flags, origin)
    (ROOT / "frozen").mkdir(exist_ok=False)
    for cell, (sources, live, config, geometry, flags, origin) in snapshot.items():
        root = ROOT / "frozen" / cell
        for side, package in (("upstream", sources), ("live", live)):
            folder = root / side / "metacog_lite_v0"
            folder.mkdir(parents=True)
            for name, content in package.items():
                (folder / name).write_bytes(content)
        (root / "reference_config.json").write_bytes(config)
        (root / "reference_env_snapshot.json").write_bytes(geometry)
        (root / "runtime_flags.json").write_text(json.dumps(flags, indent=2, sort_keys=True) + "\n")
        (root / "origin.json").write_text(json.dumps(origin, indent=2, sort_keys=True) + "\n")
        print(f"{cell}: frozen {len(sources)} source files; only native agent/trainer hooks added", flush=True)
    with (ROOT / "source_manifest.json").open("x") as f:
        json.dump({"sha256": inventory()}, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
