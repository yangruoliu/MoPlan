"""CPU checks of weight manifests, config paths, launchers and data helper imports."""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checksums_match_weights_manifest():
    checksums = json.loads((REPO / "setup" / "checksums.json").read_text())["components"]["moplan"]
    manifest = json.loads((REPO / "tools" / "weights_manifest.json").read_text())
    assert checksums["repo_id"] == manifest["repo_id"] == "MoPlan/MoPlan"
    recorded = {k: (v["size"], v["sha256"]) for k, v in checksums["files"].items()}
    released = {e["target"]: (e["size"], e["sha256"]) for e in manifest["files"]}
    assert recorded == released


def test_check_env_markers_are_released_files():
    check_env = _load(REPO / "setup" / "check_env.py", "check_env_for_test")
    released = {e["target"] for e in json.loads((REPO / "tools" / "weights_manifest.json").read_text())["files"]
                if e.get("required", True)}
    assert set(check_env.WEIGHT_MARKERS["MOPLAN_WEIGHTS"]) == released


@pytest.mark.parametrize("rel", ["configs/stage1/train.yaml", "configs/stage2/inference.yaml", "configs/stage2/sft.yaml",
                                 "configs/stage2/raft.yaml", "configs/stage2/sft_overrides.json",
                                 "configs/stage2/raft_overrides.json"])
def test_shipped_configs_exist(rel):
    assert (REPO / rel).is_file()


def test_every_referenced_repo_config_exists():
    pattern = re.compile(r"configs/(?:stage1|stage2)/[A-Za-z0-9_.-]+\.(?:yaml|json)")
    missing = set()
    for path in list(REPO.rglob("*.py")) + list((REPO / "launch").glob("*.sh")) + list((REPO / "docs").glob("*.md")):
        if "__pycache__" in path.parts:
            continue
        for rel in pattern.findall(path.read_text(errors="replace")):
            if not (REPO / rel).is_file():
                missing.add((str(path.relative_to(REPO)), rel))
    assert not missing, sorted(missing)


def _argparse_flags(script: Path) -> set[str]:
    flags = set()
    for node in ast.walk(ast.parse(script.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                    flags.add(arg.value)
    text = script.read_text()
    for group in re.findall(r"for name in \(([^)]*)\):\s*\n\s*\w+\.add_argument\('--' \+ name", text):
        flags.update("--" + n for n in re.findall(r"'([\w-]+)'", group))
    return flags


def _logical_lines(text: str):
    buffer = ""
    for line in text.splitlines():
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        yield buffer + stripped
        buffer = ""


CALL = re.compile(r"((?:scripts|setup)/[\w/.-]+\.py|generate\.py)")


def test_launcher_flags_are_defined():
    """Every --flag a launcher passes on the line that calls a repo script exists in that script's argparse."""
    problems = []
    for launcher in sorted((REPO / "launch").glob("*.sh")) + sorted((REPO / "setup").glob("*.sh")):
        for line in _logical_lines(launcher.read_text()):
            if line.lstrip().startswith("#"):
                continue
            for match in CALL.finditer(line):
                script = REPO / match.group(1)
                if not script.is_file():
                    problems.append((launcher.name, match.group(1), "missing script"))
                    continue
                rest = re.split(r"\s(?:\||;|&&|>|2>)\s|" + CALL.pattern, line[match.end():])[0]
                defined = _argparse_flags(script)
                for flag in sorted(set(re.findall(r"(?<![\w-])(--[a-z][\w-]*)", rest)) - defined - {"--help"}):
                    problems.append((launcher.name, match.group(1), flag))
    assert not problems, problems




def test_added_data_helpers_import():
    for rel in ("scripts/motionbench/ssv2_select.py", "scripts/motionbench/ssv2_instructions.py",
                "scripts/control/rerender_real.py", "scripts/data_real/p101_splits.py"):
        _load(REPO / rel, "helper_" + Path(rel).stem)
    from scripts.stage1_real import ssv2_train_select  # noqa: F401  (imports ssv2_select / ssv2_instructions)
