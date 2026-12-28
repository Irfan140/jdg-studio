"""Frozen models for review suggestions. No training or remote inference."""

import numpy as np
from PIL import Image


def features(rows, root, cfg, cache):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            vectors, scores, lengths = data["images"], data["scores"], data["lengths"]
            if (vectors.ndim != 2 or len(vectors) != len(rows)
                    or scores.shape != lengths.shape or scores.shape != (len(rows),)
                    or not all(np.isfinite(x).all() for x in (vectors, scores, lengths))):
                raise ValueError(f"Invalid CLIP cache. Remove {cache} and rerun the audit.")
            return vectors, scores, lengths
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(cfg.clip, revision=cfg.clip_revision).eval().to(device)
    processor = CLIPProcessor.from_pretrained(cfg.clip, revision=cfg.clip_revision)
    vectors, scores, lengths = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), cfg.batch_size):
            group = rows[start:start + cfg.batch_size]
            photos = []
            for row in group:
                with Image.open(root / row["file_name"]) as im:
                    photos.append(im.convert("RGB"))
            texts = [row["text"] for row in group]
            lengths.extend(map(len, processor.tokenizer(texts, truncation=False)["input_ids"]))
            inputs = processor(images=photos, text=texts, padding=True, truncation=True,
                               max_length=77, return_tensors="pt").to(device)
            result = model(**inputs)
            vectors.append(result.image_embeds.cpu().numpy())
            scores.extend((result.image_embeds * result.text_embeds).sum(-1).cpu().tolist())
            if start % (cfg.batch_size * 20) == 0:
                print("CLIP", start + len(group), "/", len(rows), flush=True)
    images = np.concatenate(vectors)
    np.savez(cache, images=images, scores=scores, lengths=lengths)
    return images, np.array(scores), np.array(lengths)


def describe(rows, root, cfg):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(cfg.vlm, revision=cfg.vlm_revision)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.vlm, revision=cfg.vlm_revision, dtype=torch.float32).eval().to(device)
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text":
         "Describe the earrings' shapes, colours and positions of decorations in one sentence."}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    reviews = []
    for row in rows:
        print("SmolVLM", len(reviews) + 1, "/", len(rows), flush=True)
        with Image.open(root / row["file_name"]) as im:
            inputs = processor(text=prompt, images=[im.convert("RGB")], return_tensors="pt").to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        answer = processor.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        reviews.append(dict(file_name=row["file_name"], text=row["text"], suggestion=answer))
    return reviews


def cluster(images, cfg):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    groups = KMeans(n_clusters=min(cfg.clusters, len(images)), n_init=10,
                    random_state=cfg.seed).fit_predict(images)
    coords = PCA(n_components=2, random_state=cfg.seed).fit_transform(images)
    similarity = images @ images.T
    np.fill_diagonal(similarity, -np.inf)
    nearest = similarity.argmax(axis=1)
    return groups, coords, nearest, similarity.max(axis=1)
