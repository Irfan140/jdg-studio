"""Bundle only the captioning launcher and its dependencies for Kaggle."""
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

BASE = Path(__file__).resolve().parents[1]
TARGET = BASE / "kaggle/kaggle_captioning.ipynb"


def snapshot():
    files = ["../versions.json", "caption.py", "prepare_dataset.py", "requirements-captioning.txt",
             "configs/captioning.yaml", "configs/captioning-32b.yaml", "review/caption-pilot-ids.csv", "review/v1-pairs.csv",
             "review/v1-cross-split.csv", "src/__init__.py", "src/data/__init__.py",
             "src/data/huggingface.py", "src/tracking/__init__.py", "src/tracking/provenance.py"]
    paths = [BASE / name for name in files] + sorted((BASE / "src/captioning").glob("*.py"))
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for path in paths:
            name = path.resolve().relative_to(BASE.parent).as_posix()
            archive.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    return base64.b64encode(buf.getvalue()).decode()


def build():
    cells = []

    def cell(source, kind="code"):
        item = dict(cell_type=kind, id=f"caption-{len(cells)}", metadata={}, source=source.splitlines(True))
        if kind == "code":
            item.update(outputs=[], execution_count=None)
        cells.append(item)

    cell("""# RingFIR · 32B NF4 pilot · V4 prompt · FP16 vision + NF4 text
Enable Internet and select GPU T4 ×2 in Kaggle. This notebook loads pinned public
weights and V1 photos, then writes review candidates only. Run the cells in order.
The first run uses 100 training images. Keep the pilot output before starting a full run.""", "markdown")
    cell('''import base64, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

snapshot = "''' + snapshot() + '''"
# Check hardware in a separate process so the notebook keeps no CUDA context.
subprocess.run([sys.executable, "-c", """
import torch
if torch.cuda.device_count() < 2:
    raise RuntimeError("Select GPU T4 ×2 in Kaggle session options and restart.")
for i in range(2):
    print("GPU", i, torch.cuda.get_device_name(i), round(torch.cuda.mem_get_info(i)[0]/2**30, 1), "GiB free")
"""], check=True)
work = Path("/kaggle/working")
bundle = Path("/kaggle/temp/jdg-caption")
bundle.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(snapshot))) as archive:
    archive.extractall(bundle)
project = bundle / "training"
os.environ["HF_HOME"] = "/kaggle/temp/jdg-hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                str(project / "requirements-captioning.txt")], check=True)''')
    cell('''# Set LIMIT to None only after reviewing the pilot.
LIMIT = 100
GPUS = 2  # Both GPUs hold one model.
# To resume across sessions, attach previous output and specify its run folder.
RESTORE_FROM = None
output = work / ("captions-32b-v4-full" if LIMIT is None else f"captions-32b-v4-{LIMIT}")
if RESTORE_FROM and not output.exists():
    shutil.copytree(RESTORE_FROM, output)
command = [sys.executable, "-u", "caption.py", "--config", "configs/captioning-32b.yaml", "--output", str(output), "--gpus", str(GPUS)]
if LIMIT is not None:
    command.extend(["--limit", str(LIMIT)])
subprocess.run(command + ["--check"], cwd=project, check=True)''')
    cell('''# Re-run this cell after an interruption to reuse completed image records.
import time
started = time.monotonic()
subprocess.run(command + ["--resume"], cwd=project, check=True)
print("Elapsed minutes including model loading", round((time.monotonic()-started)/60, 1))''')
    cell('''import pandas as pd
review = pd.read_csv(output / "review.csv", keep_default_na=False)
print("Retried:", (review["attempt_count"] == 2).sum())
print("Selected second attempt:", (review["selected_attempt"] == 2).sum())
print("Within 18–30 words:", review["proposed"].str.split().str.len().between(18,30).sum())
print("V3 phrase recurrence:", review["proposed"].str.contains("along the lower edge", case=False).sum())
display(review["flags"].replace("", "no flags").value_counts())
print("Captions needing regeneration or manual entry:", (review["proposed"] == "").sum())
from PIL import Image
import json
run = json.loads((output / "run.json").read_text())
root = Path(os.environ["HF_HOME"]) / "jdg" / run["source"]["revision"]
# Change the slice to review more examples.
for row in review.iloc[:10].itertuples():
    with Image.open(root / row.file_name) as im:
        im.thumbnail((320, 320))
        display(im.copy())
    print(row.file_name, row.flags)
    print("Tone and style", row.tone, row.style)
    print("Top / middle / bottom", row.top, "/", row.middle, "/", row.bottom)
    print("Original", row.original)
    print("Proposed", row.proposed)
print("Save this entire output folder for resuming:", output)''')
    cell('''from IPython.display import FileLink

archive_path = shutil.make_archive(str(output), "zip", root_dir=output)
display(FileLink(os.path.relpath(archive_path)))''')
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")))


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1) + "\n")
