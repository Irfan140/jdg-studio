import re

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    model: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    gpus: int = Field(ge=1, le=2)
    batch_size: int = Field(ge=1, le=8)
    max_new_tokens: int = Field(ge=16, le=256)
    seed: int = Field(ge=0)
    sharded_nf4: bool = False

    @model_validator(mode="after")
    def check_sharding(self):
        if self.sharded_nf4 and (self.gpus != 2 or self.batch_size != 1):
            raise ValueError("The 32B pilot requires two GPUs and batch size one")
        return self


def flags(text, tokens):
    issues = []
    if not text.startswith("A pair of ") or "earring" not in text.lower():
        issues.append("format")
    if not 18 <= len(text.split()) <= 30:
        issues.append("length")
    if not text.endswith(".") or text.count(".") != 1 or "\n" in text:
        issues.append("sentence")
    if re.search(r"\b(diamonds?(?!-shaped)|rubies|ruby|sapphires?|emeralds?|pearls?|enamel|gemstones?|(?<!-)\b(?:gold|silver)(?![- ]toned?\b)|sterling silver|karat|platinum|zirconia|[0-9]+k)\b", text, re.I):
        issues.append("material_claim")
    if re.search(r"\b(?:dolphin|balloon|tooth|cowboy|ganesha|celtic|peacock|inspired|resembles?)\b", text, re.I):
        issues.append("check_motif")
    if re.search(r"\b(?:single|one|two(?!-tone)|three|four|five|six|seven|eight|nine|ten|\d+)\b", text, re.I):
        issues.append("check_count")
    if re.search(r"\b(?:clasps?|fasten\w*|prongs?|bezel|inlay|no visible|without)\b", text, re.I):
        issues.append("check_construction")
    if tokens > 77:
        issues.append("clip_limit")
    return issues


class Observation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    tone: str
    style: str
    top: str
    middle: str
    bottom: str
    caption: str = Field(min_length=1)


def parse_answer(raw):
    from pydantic import ValidationError

    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I)
    try:
        parts = Observation.model_validate_json(body).model_dump()
    except ValidationError:
        return "", {}, ["invalid_structure"]
    text = parts.pop("caption")
    issues = []
    if not any(parts[k] for k in ("top", "middle", "bottom")):
        issues.append("missing_parts")
    evidence = " ".join(parts.values()).lower()
    words = r"\b(?:red|green|blue|pink|black|white|purple|orange|yellow|brown|clear|gold|silver|hoops?|hearts?|flowers?|stars?)\b"
    def terms(value):
        return {w.rstrip("s") for w in re.findall(words, value.lower())}

    if terms(text) - terms(evidence):
        issues.append("unsupported_detail")
    if re.search(r"\bhoops?\b", text, re.I) and "hoop" not in parts["style"].lower():
        issues.append("check_hoop")
    colours = r"\b(?:red|green|blue|pink|black|white|purple|orange|yellow|brown|clear)\b"
    observed = set(re.findall(colours, evidence))
    if observed - set(re.findall(colours, text.lower())):
        issues.append("check_omitted_colour")
    for position, synonyms in (("top", "top|upper"), ("bottom", "bottom|lower"),
                                ("middle", "middle|centre|center")):
        pattern = rf"({colours})(?:\s+\w+){{0,2}}?\s+(?:at|near|along|in) the (?:{synonyms})\b"
        for colour in re.findall(pattern, text.lower()):
            if colour not in parts[position].lower():
                issues.append("check_placement")
                return text, parts, issues
    return text, parts, issues
