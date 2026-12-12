"""Write or verify a complete source-package manifest without importing solver modules."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


def package_manifest(root):
    excluded = {"__pycache__", ".pytest_cache", ".git", ".venv"}
    paths = sorted(p for p in root.rglob("*") if not set(p.relative_to(root).parts) & excluded
                   and p.relative_to(root).parts[0] != "runs")
    out = {}
    for path in paths:
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"symbolic link in source package: {name}")
        if not path.is_file() or name == "MANIFEST_SHA256.json":
            continue
        data = path.read_bytes()
        if path.suffix == ".py":
            ast.parse(data, filename=name)
        if path.suffix == ".json":
            json.loads(data)
        out[name] = sha256(data).hexdigest()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--write", action="store_true", help="create manifest for a release archive")
    a = p.parse_args()
    current = package_manifest(a.root)
    manifest = a.root / "MANIFEST_SHA256.json"
    if a.write:
        manifest.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    if expected != current:
        missing = sorted(set(expected) - set(current))
        extra = sorted(set(current) - set(expected))
        changed = sorted(k for k in expected.keys() & current.keys() if current[k] != expected[k])
        p.exit(1, f"Manifest mismatch\nMissing: {missing}\nExtra: {extra}\nChanged: {changed}\n")
    print(json.dumps({"files": len(current), "syntax_and_hashes": "OK", "dynamic_tests_executed": False}))


if __name__ == "__main__":
    main()
