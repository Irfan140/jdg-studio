from PIL import Image

from .prompts import PROMPT


class Captioner:
    def __init__(self, config, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        self.config = config
        self.processor = AutoProcessor.from_pretrained(config.model, revision=config.revision)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            config.model, revision=config.revision, dtype=torch.float16,
            device_map={"": device}, attn_implementation="sdpa").eval()

    def __call__(self, paths, prompt=PROMPT):
        import torch

        chats = []
        for path in paths:
            with Image.open(path) as image:
                content = [{"type": "image", "image": image.convert("RGB")},
                           {"type": "text", "text": prompt}]
                chats.append([{"role": "user", "content": content}])
        inputs = self.processor.apply_chat_template(
            chats, tokenize=True, padding=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False,
                                         max_new_tokens=self.config.max_new_tokens)
        return [s.strip() for s in self.processor.batch_decode(
            output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)]
