import hashlib
import json


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def initialise(out, settings, resume):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run.json"
    if path.exists():
        if not resume or json.loads(path.read_text()) != settings:
            raise ValueError("Existing run. Use --resume with identical settings or choose a new output.")
    elif any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    else:
        write(path, settings)
    (out / "records").mkdir(exist_ok=True)


def record_path(out, row):
    key = hashlib.sha256(row["file_name"].encode()).hexdigest()
    return out / "records" / f"{key}.json"


def restore(out, row):
    path = record_path(out, row)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if (record["file_name"] != row["file_name"] or record["original"] != row["text"]
            or not isinstance(record["proposed"], str)):
        raise ValueError(f"Invalid checkpoint {path}")
    return record
