"""Isolation test: no module under src/rek imports the custodian tree."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "rek"


def test_src_never_imports_custodian():
    offenders = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in {"import_module", "__import__"}:
                names = [a.value for a in node.args[:1] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            if any(n.split(".")[0] == "custodian" for n in names):
                offenders.append(str(path))
    assert not offenders


def test_worker_imports_only_contracts_from_rek():
    text = (Path(__file__).resolve().parents[2] / "custodian" / "oracle_worker.py").read_text()
    tree = ast.parse(text)
    rek = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("rek")}
    assert rek == {"rek.contracts"}
