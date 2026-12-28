"""Collect source errors before the strict training loader stops at the first one."""
import json
from pathlib import Path
from PIL import Image


def inspect_local(root):
    root = Path(root).resolve()
    seen = set()
    issues = []
    for number, line in enumerate((root / "metadata.jsonl").read_text().splitlines(), 1):
        try:
            row = json.loads(line)
            path = (root / row["file_name"]).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path in seen:
                raise ValueError("Missing, external or repeated image")
            seen.add(path)
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError("Missing caption")
            with Image.open(path) as im:
                im.load()
                if im.width != im.height:
                    raise ValueError("Non-square image")
        except (KeyError, TypeError, ValueError, OSError, Image.DecompressionBombError) as exc:
            issues.append({"line": number, "issue": str(exc)})
    unused = sorted(str(p.relative_to(root)) for p in (root / "images").rglob("*")
                    if p.is_file() and p.resolve() not in seen)
    return {"errors": issues, "unreferenced_files": unused}
