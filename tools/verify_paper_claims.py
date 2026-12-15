"""Verify paper-facing claims against frozen experimental artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "reproducibility" / "paper-claims-v2.1.0.json"


def _load_json(path: Path) -> Any:
    """Load one UTF-8 JSON document from ``path``."""
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _select(value: Any, steps: list[Any]) -> Any:
    """Resolve mapping keys, list indices, and declarative list selectors."""
    current = value
    for step in steps:
        if isinstance(step, str):
            if not isinstance(current, dict) or step not in current:
                raise KeyError(f"Missing mapping key {step!r}")
            current = current[step]
            continue
        if isinstance(step, int):
            if not isinstance(current, list):
                raise TypeError(f"Cannot index {type(current).__name__} with {step}")
            current = current[step]
            continue
        if isinstance(step, dict) and set(step) == {"find"}:
            condition = step["find"]
            if not isinstance(condition, dict) or len(condition) != 1:
                raise ValueError("A find selector must contain exactly one field/value pair")
            if not isinstance(current, list):
                raise TypeError("A find selector can only search a list")
            field, expected = next(iter(condition.items()))
            matches = [
                item
                for item in current
                if isinstance(item, dict) and item.get(field) == expected
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one list item with {field}={expected!r}, found {len(matches)}"
                )
            current = matches[0]
            continue
        raise ValueError(f"Unsupported selector step: {step!r}")
    return current


def _equal(actual: Any, expected: Any, tolerance: float) -> bool:
    """Compare values exactly, except for finite numeric tolerance."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(float(actual), float(expected), abs_tol=tolerance, rel_tol=0.0)
    return actual == expected


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_claims(spec_file: Path, root: Path = ROOT) -> dict[str, Any]:
    """Evaluate every claim in ``spec_file`` and return a machine-readable report."""
    spec = _load_json(spec_file)
    cache: dict[Path, Any] = {}
    results: list[dict[str, Any]] = []

    for claim in spec["claims"]:
        source = root / claim["source"]
        kind = claim.get("kind", "json_value")
        try:
            if kind == "json_value":
                if source not in cache:
                    cache[source] = _load_json(source)
                actual = _select(cache[source], claim.get("select", []))
            elif kind == "file_sha256":
                actual = _sha256(source)
            else:
                raise ValueError(f"Unsupported claim kind: {kind}")
            tolerance = float(claim.get("tolerance", 0.0))
            passed = _equal(actual, claim["expected"], tolerance)
            error = None
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            actual = None
            passed = False
            error = f"{type(exc).__name__}: {exc}"

        results.append(
            {
                "id": claim["id"],
                "manuscript": claim["manuscript"],
                "source": claim["source"],
                "expected": claim["expected"],
                "actual": actual,
                "passed": passed,
                "error": error,
            }
        )

    failed = [result for result in results if not result["passed"]]
    return {
        "schema_version": 1,
        "release": spec["release"],
        "spec_file": str(spec_file.relative_to(root)),
        "claim_count": len(results),
        "passed_count": len(results) - len(failed),
        "failed_count": len(failed),
        "conforms": not failed,
        "results": results,
    }


def main() -> None:
    """Parse arguments, verify the claim registry, and optionally write a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = verify_claims(args.spec.resolve())
    rendered = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    raise SystemExit(0 if report["conforms"] else 1)


if __name__ == "__main__":
    main()
