# RingFIR jewellery generation

Train a Stable Diffusion 1.5 attention LoRA on the cleaned RingFIR earring images. This follows the layout of [Irfan140/GAN](https://github.com/Irfan140/GAN). The U-Net attention adapters are trainable. The VAE, text encoder and original U-Net parameters stay frozen.

Run local commands from `training/` after running `cd training` at the repository root. Data stays in `../data/`. Tracking can use `training/.env` (copy `.env.example` inside `training/` to get started). The original 1,200-step adapter is the [selected default](evaluation/finalists/README.md).

Active training and evaluation require Python 3.11 or newer. Use a fresh environment when upgrading from Transformers 4.

## Audit the dataset before changing it

Use the training Python environment. Install the optional audit dependencies once.

```bash
python -m pip install -r requirements-audit.txt
python audit.py --stage core
python audit.py --stage all
```

The default `core` pass needs no model downloads. It checks image decoding,
metadata, repeated content, quality outliers, caption vocabulary and split
overlap. The `all` pass also runs CLIP on every pair, clusters the images
and asks SmolVLM to describe the 12 lowest-scoring pairs. Both models run
locally. Their revisions and thresholds are in `configs/audit.yaml`.
After downloading weights, set `HF_HUB_OFFLINE=1` for offline local runs.
To audit the published release, add `--source huggingface --revision v1.0.0`.
Use `--data PATH` for another local folder with `images/` and `metadata.jsonl`.

Open `outputs/audit/all/report.html` for comparison sheets and CSV links.
Choose a different `--output` for each dataset version. Copy any review notes
out of the output folder before rerunning a stage. The audit never rewrites
source photos or captions. The fingerprint in `versions.json` covers ordered
split membership, filenames, captions and original image bytes.

- Filter `duplicates.csv` by `cross_split` first. Perceptual hashes within six
  bits are candidates, ranked by mean absolute RGB difference on 96 × 96
  thumbnails. White backgrounds can make different designs look similar.
  Compare with `cross_split_neighbours.csv`, which uses CLIP similarity.
- Inspect `image_quality.csv` for unusually small foregrounds, blur or crops.
  The 1st and 99th percentiles identify outliers even in a clean dataset.
- Use `caption_issues.csv` to review repeated wording and sparse descriptions
  (under eight words or fewer than two recognised attributes). Keyword counts
  measure wording. A missing keyword does not establish that the design is absent.
- Compare the lowest 5% of CLIP scores with the photos. SmolVLM descriptions
  are unverified suggestions. Never replace captions automatically.
- Record confirmed changes in a separate V2 manifest. Keep related views of a
  design in one split and reserve unseen design families for final evaluation.

## Prepare the V2 split for Kaggle

After the full V1 audit, run `python prepare_dataset.py`. It applies the
[review decisions](AUDIT-V1.md) and writes
`outputs/audit/v2-draft/proposed-split.csv`. It checks any existing draft
for differences before returning. The original photos and captions stay
unchanged. Use the [caption guide](review/CAPTIONS.md) when generating
training captions in Kaggle.

## Caption the training images on Kaggle

Import [kaggle_captioning.ipynb](kaggle/kaggle_captioning.ipynb) into Kaggle,
enable Internet and select two T4 GPUs. Run the cells in order. The notebook
includes a code snapshot and retrieves the pinned V1 dataset from Hugging
Face. It verifies the fingerprint and applies the recorded review decisions.
No image upload, Git checkout or prior audit outputs are needed.

The pilot uses 100 fixed training filenames in [the pilot list](review/caption-pilot-ids.csv).
Each of the 16 V1 visual clusters contributes six or seven examples, drawn
round-robin after shuffling each cluster in audit row order with seed 42.
The full run includes all 2,433 provisional training images, including the pilot.
The 144 validation rows stay excluded. No original captions are sent to the VLM.

The Kaggle notebook defaults to [Qwen3-VL-32B NF4](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-bnb-4bit).
Select two T4s. One process splits the model across both cards, using FP16
compute and batch size one. Allow space for about 20.4 GB of model files
plus the dataset and download cache. The pilot keeps the V4 prompt and
sample fixed. Check elapsed time and peak allocation before scaling up.
Use only matching 32B outputs for resume. For the CLI, add
`--config configs/captioning-32b.yaml` and use a separate output directory.

The CLI defaults to the original 4B baseline.
[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
runs in FP16 with one independent replica per GPU, one image per batch by
default. The weights alone take about 8.3 GiB per device. Check the printed
peak allocation during the pilot. Adjust batch size in configs/captioning.yaml
and rebuild the notebook if needed. Use --gpus 1 for a single GPU with the 4B CLI.

The equivalent commands from training/ in a GPU environment with CUDA
PyTorch, torchvision and requirements-captioning.txt installed are

```bash
python caption.py --check --limit 100
python caption.py --limit 100 --output outputs/pilot-v4
python caption.py --limit 100 --output outputs/pilot-v4 --resume
```

The fourth pilot keeps the same image order, Qwen revision and GPU settings.
The generation budget is 192 tokens for the JSON response. Only the caption
is measured against the 77-token CLIP limit. The model describes tone, style
and the top, middle and bottom before writing the caption. Compare these
fields against the image. Flags such as check_count and check_motif request
inspection and do not prove an error. Invalid JSON or missing fields leave
the proposal blank with invalid_structure. The raw response stays in records/.
The final cell creates captions-32b-v4-100.zip. Keep all earlier ZIPs separately.
Use RESTORE_FROM only for a matching structured run.

Pilot 4 targets 18–30 words. Length, counts, motifs, construction and
omitted colours are review hints and alone do not trigger regeneration.
JSON, format, missing observations, CLIP overflow, material claims and
conflicting details trigger one targeted retry. Selection prefers valid JSON,
then CLIP fit, fewer factual conflicts, target length and fewer remaining
correctable issues. Ties retain the first answer. Repeated
captions are flagged after merging and do not trigger another GPU pass.
The records folder retains all attempts. Review the selected caption against
the photo, especially counts and placement. A missing warning does not
guarantee accuracy. The notebook displays retry counts and length coverage.

Keep the entire captions-32b-v4-100 output directory, including run.json and records/.
Rerun the generation cell to resume. Across sessions, attach saved output as
input and point RESTORE_FROM to that directory. Settings must match. Keep
review edits in a separate copy because review.csv is regenerated on resume.
Review the images using the [caption guide](review/CAPTIONS.md). Flags cover
format, length, repeated captions, potential material claims and the SD text
token limit. They cannot establish visual correctness.

After review, set LIMIT and RESTORE_FROM to None to generate a fresh full run
in captions-32b-v4-full. No automatic publication or LoRA training occurs.
After editing bundled code, configuration or review inputs, regenerate the
snapshot with `python kaggle/build_captioning.py`.

## Validate settings before a run

Pydantic checks settings before loading data or a model. Use these CPU-only
commands to validate YAML and overrides without downloading files or using CUDA.

```bash
python train.py --check-config --source huggingface --revision v1.0.0
python tune.py --check-config --trials 4
python evaluate.py --check-config --strength 0.8
```

Unknown settings, non-finite values, invalid LoRA parameters, incompatible
tuning ranges and missing source settings produce a command-line error.
Use full 40-character commit IDs for the base and CLIP models. Dataset
revisions can be tags or commits. Use `python train.py --check` to also check
the actual dataset. Configuration-only checks do not verify remote availability.

## Choose the dataset

Install the dependencies in `requirements.txt` first. Local PNGs and metadata
remain the default. To use [RingFIR Captioned](https://huggingface.co/datasets/Irfan140/RingFIR-Captioned)
without preparing a ZIP, run the CPU check from `training/`.

```bash
python train.py --source huggingface --revision v1.0.0 --check
```

Both `train.py` and `tune.py` accept these source and revision flags.
To persist the choice, set `source: huggingface`, `repository` and `revision`
in `configs/data.yaml`. Use a tag or full commit ID. An explicit `--data PATH`
selects local loading. RINGFIR_ROOT only applies in local mode.

The Hub loader follows the published train and validation order, independent of
the local split seed and fraction. It expects RingFIR-format Parquet shards under
`data/` listed in `SHA256SUMS`, with embedded PNG bytes, file_name, text and
sha256 columns. It checks shard and image hashes, then caches the PNGs under
`$HF_HOME/jdg/<commit>/images`. Allow space for both the Parquet files and PNGs.
After a successful download, set `HF_HUB_OFFLINE=1` to reuse a cached revision.
The check also decodes each image. The public V1 dataset needs no access token.

## Experiment provenance

Each training attempt, including resumes and Optuna trials, writes a separate
`runs/<id>.json` under its output folder. Keep this manifest with the adapter.
It captures the effective configuration, dataset source and SHA-256, split sizes,
base model ID and revision, training source digest, Git commit and dirty flag.
Hub runs also record the dataset repository, requested revision and resolved commit.
For local data, use the digest as the version identifier. MLflow receives the
manifest and provenance parameters when enabled.

The dataset digest covers the ordered train and validation rows, including each
relative filename, caption and image content. Moving the dataset preserves its
identity. Existing checkpoints and Optuna studies from before content hashing
cannot be resumed with this format. Use the earlier training code for those runs
or start in a fresh output directory. Exported LoRA weights are unchanged.

Pin the base model to a full Hub commit in `configs/model.yaml`. The default
revision applies to new runs and does not establish which revision V1 used.
Kaggle records the source commit at notebook generation time. Regenerate the
notebook after committing source changes. A standalone copy without Git or
embedded revision metadata records a null commit and still hashes the source.

## Kaggle quick start

For Hub data, import `kaggle/kaggle_train.ipynb`, enable Internet, select a GPU,
set `SOURCE = "huggingface"` and `REVISION = "v1.0.0"` in the first code cell,
then go to step 3. The notebook forwards the same source to checking, tuning,
training and resume. Keep the same revision when resuming.

For local data, keep `SOURCE = "local"` and follow these steps.

Run `python kaggle/build.py --data` to generate the upload ZIP from `../data/ringfir_captioned/`.

1. Create a private Kaggle dataset from `kaggle/ringfir_training.zip`. The extracted folder should contain `metadata.jsonl` and `images/`. Keep the original PNG filenames. Review dataset and model usage rights before publishing any outputs.
2. Import `kaggle/kaggle_train.ipynb` into Kaggle and attach the dataset. Select a single GPU such as a T4 and enable Internet for packages and weights. The notebook includes the project source. No GitHub repo or additional code upload is needed.
3. Run all with `MODE = "smoke"`. This tests two optimizer updates, validation, saving and reloading the adapter, and generates a comparison. The first model download can take time. If a model token is needed, attach a Kaggle secret called `HF_TOKEN`.
4. Set `MODE = "train"` for a fresh run and save a Kaggle version with outputs. Use a fresh session if the target already contains a checkpoint. The smoke run writes to a separate directory. Default training uses 1,200 optimizer steps, about 1.96 passes through 2,450 training images.
5. Inspect `outputs/evaluation/comparison.png`. Each column uses the same seed and prompt for the base model above and the adapted model below. Check motif fidelity, paired symmetry, colour, variety and resemblance to training examples.

### DagsHub and MLflow

Local MLflow SQLite tracking is the notebook default. To use DagsHub, create or choose a project there and enable the following three Kaggle Secrets for this notebook. Set `USE_DAGSHUB = True` before running the setup cells.

| Secret | Value |
| --- | --- |
| MLFLOW_TRACKING_URI | https://dagshub.com/YOUR_USERNAME/YOUR_REPOSITORY.mlflow |
| MLFLOW_TRACKING_USERNAME | DagsHub username |
| MLFLOW_TRACKING_PASSWORD | DagsHub token with write access to that repository |

The code uses the MLflow client directly as in the GAN project. It logs run parameters, sampled losses, config, history, loss curve and best adapter. Each resume starts another tracking run. Remote setup failures stop training. Subsequent logging failures warn and leave local files available. Keep credentials in Secrets or an ignored .env file. Avoid reusing a URI pointing at the GAN experiment.

### Outputs and recovery

| Path under /kaggle/working/outputs | Purpose |
| --- | --- |
| best/pytorch_lora_weights.safetensors | Adapter with the lowest measured validation loss |
| final/pytorch_lora_weights.safetensors | Last adapter |
| latest.pt | Latest optimizer, adapter, step, scaler, random states and loss history |
| config.yaml and validation.json | Effective settings and held-out filenames with captions |
| history.json and loss.png | Per-update training loss and periodic validation loss |
| evaluation/ | Base and adapted sample grid and prompts |

Keep the whole output folder, including `best/`. Files written to the live session can disappear if the session ends before outputs are saved. For shorter sessions, lower TOTAL_STEPS, save a version, then attach the saved notebook output as input. Set MODE to "resume", RESUME to the attached latest.pt path and TOTAL_STEPS to a **larger cumulative target**. Keep the same data, model, seed, learning rate and accumulation settings. A moved dataset is fine. For a tuned run, attach the same best_params.json and set PARAMS to its path. Keep LR unset unless you previously overrode it. Each checkpoint replaces the previous latest.pt every 100 updates and at completion. Only load checkpoints you trust.

### Settings and layout

- `configs/data.yaml` controls resolution, validation fraction and workers. The seeded 5% split holds out 129 images. It is image-level, so similar designs may appear in both sets.
- `configs/model.yaml` sets the [base model](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), LoRA rank and attention targets. Rank and alpha are both 8 by default.
- `configs/train.yaml` controls AdamW, learning rate 0.0001, batch size 1, accumulation 4, checkpoint intervals, prompts, tracking and tuning. Training uses FP16 mixed precision and gradient checkpointing. The VAE and trainable weights use FP32.
- `src/data`, `src/models`, `src/training`, `src/tracking`, `src/tuning`, `src/evaluation` and `src/utils` contain the reusable implementation.
- Validation estimates denoising MSE on the same 24 held-out examples with fixed noise every 200 steps and at the end. Set validation_images to 129 to use the complete split. This loss is a proxy for visual quality.

## Optuna and CLIP checkpoint selection

Use the original training dataset and a fresh GPU session. The notebook includes the code. Enable Internet and use PyTorch 2.6 or newer. DagsHub uses the same secrets as baseline training.

1. Set `MODE = "smoke"` and `TUNE = True` to run two updates and exercise CLIP selection. Confirm that the selection grid, selection.json and selected adapter appear.
2. Switch to `MODE = "tune"` and run from the settings cell. Four sequential 200-update trials run by default. This mode stops after the search. Download RingFIR_tuning.zip. Running it again adds TRIALS new attempts to the same SQLite study.
3. Inspect trials.csv, each trial's selection.json and selection grids. Check shape, detail, symmetry and fidelity. The question is whether the winner improves on trial 0, which uses the baseline hyperparameters for the same short budget.
4. For full training set `MODE = "train"`, `TUNE = False`, `LR = None` and `PARAMS = "/kaggle/working/tuning/best_params.json"` in the same session. In a new session use the attached file path. Set TOTAL_STEPS to 1200 for the initial comparison. Setting TUNE to True in train mode runs another search and then trains automatically.
5. Save the selected adapter and the original validation winner. Evaluate both on fresh prompts and seeds. Keep the existing 1,200-step baseline for comparison.

### Search and selection

Optuna searches log learning rates from 0.00003 to 0.0002, rank 4/8/16, alpha-to-rank ratios 0.5/1/2 and accumulation 2/4 with microbatch 1. Trials have equal optimizer-step budgets. Accumulation 4 sees twice the images of accumulation 2. Four attempts are a screening run. Use more trials if you have GPU time. The sampler starts with three startup trials including the baseline.

Training duration is selected among exported validation checkpoints. Trials compare steps 100 and 200. Full runs compare every 200 updates and the final step. After training the pipeline frees training weights, reloads saved adapters and generates six prompts at two fixed seeds each. This adds 96 images for four default trials. Tuning prompts and seeds differ from the earlier benchmark. The CLIP revision is pinned in configs/train.yaml.

For each image, subtract the highest cosine similarity to another tuning prompt from similarity to its assigned prompt. The score to maximize is mean CLIP margin minus 0.1 times validation MSE. The weight is a configurable heuristic. Inspect mean cosine, retrieval rate, loss and the grids individually. CLIP can miss fine geometry and pair symmetry. The scores are specific to this prompt set and cannot be compared numerically with the ten-prompt benchmark.

- **selected/** contains the highest-scoring adapter. Alpha scaling is folded into the exported weights. Use adapter strength 0.8 for the same inference conditions.
- **best/** remains the minimum-loss adapter. **final/** is the last adapter. **latest.pt** resumes training at the last saved optimizer step.
- **candidates/** holds the scored adapters. Keep this directory for comparisons when resuming. Missing earlier candidates are excluded.
- **best_params.json** transfers learning rate, rank, alpha and gradient accumulation. The screening step is recorded for reference. Full training chooses its own duration.
- **study.db** preserves the search. Keep the full tuning directory when moving a study between sessions. An incompatible data split or configuration requires a new directory.

## Reading the dataset

Use `src.data.dataset.load_rows(root, verify=True)` to check the files and read
pairs in metadata order. Pass these rows to `split_rows(rows, 42, 0.05)` to
reproduce the V1 train and validation lists without reordering the source rows.
Kaggle packaging with `--data` requires Pillow and verifies images before opening the ZIP for writing.

## Development

Run from `training/`. Rebuild the notebook after changing code or configurations. Add --data when the cleaned dataset changes. The ZIP is ignored by Git.

```bash
python kaggle/build.py --data
python -m pip install -r requirements.txt
python train.py --check
python -m unittest discover -s tests
```

The following commands require CUDA. Set RINGFIR_ROOT or pass --data to change the dataset folder. Set MLFLOW_TRACKING_URI and credentials via .env for remote logging, or use --no-mlflow to disable logging.

```bash
python tune.py --output tuning --trials 4 --steps 200
python train.py --params tuning/best_params.json --output tuned --steps 1200
python evaluate.py --adapter tuned/selected --output tuned/evaluation --strength 0.8
python train.py --output outputs --steps 1200
python train.py --output outputs --resume outputs/latest.pt --steps 1600
python evaluate.py --adapter outputs/best --prompt "Gold-tone earrings with open butterfly wings and clear stones"
```

See the [Diffusers LoRA guide](https://huggingface.co/docs/diffusers/training/lora) and [DagsHub MLflow integration guide](https://dagshub.com/docs/integration_guide/mlflow_tracking/).
