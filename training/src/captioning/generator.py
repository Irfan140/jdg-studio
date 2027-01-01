from .checkpoint import record_path, restore, write
from .prompts import PROMPT, RETRY
from .validator import flags, parse_answer


def assess(raw, tokenize):
    text, parts, issues = parse_answer(raw)
    count = len(tokenize(text)["input_ids"]) if text else 0
    if text:
        issues.extend(flags(text, count))
    return dict(proposed=text, tokens=count, flags=issues, attributes=parts, raw=raw)


def rank(attempt):
    # Prefer usable output and fewer factual warnings before optimising length.
    issues = set(attempt["flags"])
    return ("invalid_structure" in issues, "clip_limit" in issues,
            len(issues - {"length", "sentence", "format"}), len(issues))


def batches(rows, root, out, size, generate, tokenize):
    for start in range(0, len(rows), size):
        batch = rows[start:start+size]
        answers = generate([root / row["file_name"] for row in batch])
        for row, raw in zip(batch, answers, strict=True):
            first = assess(raw, tokenize)
            attempts = [first]
            if first["flags"]:
                feedback = RETRY.format(issues=", ".join(first["flags"]),
                                        words=len(first["proposed"].split()))
                retry, = generate([root / row["file_name"]], prompt=PROMPT + "\n" + feedback)
                attempts.append(assess(retry, tokenize))
            selected = min(range(len(attempts)), key=lambda i: rank(attempts[i]))
            write(record_path(out, row), dict(file_name=row["file_name"], original=row["text"],
                  attempts=attempts, selected_attempt=selected+1, **attempts[selected]))
        print(f"Saved {min(start+size, len(rows))}/{len(rows)} on worker", flush=True)


def worker(rank, shards, root, out, config, tokenize):
    import torch
    from .model import Captioner

    torch.cuda.set_device(rank)
    torch.manual_seed(config.seed)
    device = f"cuda:{rank}"
    model = Captioner(config, device)
    batches(shards[rank], root, out, config.batch_size, model, tokenize)
    print(device, "peak allocated GiB", round(torch.cuda.max_memory_allocated(rank)/2**30, 2))


def run(rows, root, out, config, tokenize):
    import torch

    pending = [r for r in rows if restore(out, r) is None]
    if not pending:
        return
    count = min(config.gpus, len(pending))
    if torch.cuda.device_count() < count:
        raise RuntimeError(f"Select {count} GPUs in Kaggle or adjust --gpus")
    shards = [pending[i::count] for i in range(count)]
    torch.multiprocessing.spawn(worker, args=(shards, root, out, config, tokenize), nprocs=count)
