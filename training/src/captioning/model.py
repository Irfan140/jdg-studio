from PIL import Image

from .prompts import PROMPT


def dual_t4_map(layers):
    # Leave room on GPU 0 for the vision encoder and image inputs.
    prefix = "model.language_model."
    return {"model.visual": 0, prefix + "embed_tokens": 0, prefix + "rotary_emb": 0,
            prefix + "norm": 1, "lm_head": 1,
            **{prefix + f"layers.{i}": int(i >= layers // 2 - 2) for i in range(layers)}}


def configure_t4_nf4(quant):
    if quant.get("bnb_4bit_quant_type") != "nf4" or not quant.get("load_in_4bit"):
        raise ValueError("Expected a prequantized NF4 checkpoint")
    quant["bnb_4bit_compute_dtype"] = "float16"
    # Transformers matches prefixes or suffixes. "visual" alone misses
    # model.visual.blocks.0.attn.qkv, which has no packed NF4 state.
    skipped = quant.get("llm_int8_skip_modules") or []
    quant["llm_int8_skip_modules"] = list(dict.fromkeys([*skipped, "model.visual"]))


def verify_nf4_layout(model):
    from bitsandbytes.nn import Linear4bit

    count = 0
    for name, layer in model.named_modules():
        if isinstance(layer, Linear4bit):
            if not name.startswith("model.language_model.layers."):
                raise RuntimeError(f"Unexpected NF4 layer outside the text decoder: {name}")
            if getattr(layer.weight, "quant_state", None) is None and getattr(layer, "quant_state", None) is None:
                raise RuntimeError(f"Missing NF4 state for {name}")
            count += 1
    # This checkpoint packs four attention and three MLP projections per layer.
    expected = 7 * model.config.text_config.num_hidden_layers
    if count != expected:
        raise RuntimeError(f"Expected {expected} NF4 decoder projections, found {count}")
    print(f"Verified {count} NF4 text projections and unquantized vision encoder", flush=True)


def align_t4_weights(model):
    """Some prequantized checkpoints retain BF16 weights alongside FP16 biases."""
    import torch

    # Preserve packed NF4 parameters, quantization state and FP32 buffers.
    with torch.no_grad():
        for param in model.parameters():
            if param.dtype == torch.bfloat16:
                param.data = param.data.half()


def verify_patch_precision(projection):
    import torch

    weight, bias = projection.weight, projection.bias
    if weight.dtype != torch.float16 or (bias is not None and bias.dtype != weight.dtype):
        raise RuntimeError(f"Expected FP16 patch projection, got {weight.dtype} and "
                           f"{bias.dtype if bias is not None else 'no bias'}")
    print("T4 vision patch projection verified", weight.dtype, weight.device, flush=True)


class Captioner:
    def __init__(self, config, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        self.config = config
        self.processor = AutoProcessor.from_pretrained(config.model, revision=config.revision)
        self.processor.tokenizer.padding_side = "left"
        options = {"device_map": {"": device}}
        if config.sharded_nf4:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(config.model, revision=config.revision)
            configure_t4_nf4(cfg.quantization_config)
            options = {"config": cfg, "device_map": dual_t4_map(cfg.text_config.num_hidden_layers)}
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            config.model, revision=config.revision, dtype=torch.float16,
            **options, attn_implementation="sdpa").eval()

        if config.sharded_nf4:
            verify_nf4_layout(self.model)
            align_t4_weights(self.model)
            projection = self.model.model.visual.patch_embed.proj
            verify_patch_precision(projection)

    def __call__(self, paths, prompt=PROMPT):
        import torch

        chats = []
        for path in paths:
            with Image.open(path) as image:
                content = [{"type": "image", "image": image.convert("RGB")},
                           {"type": "text", "text": prompt}]
                chats.append([{"role": "user", "content": content}])
        inputs = self.processor.apply_chat_template(
            chats, tokenize=True, processor_kwargs={"padding": True}, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False,
                                         max_new_tokens=self.config.max_new_tokens)
        return [s.strip() for s in self.processor.batch_decode(
            output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)]
