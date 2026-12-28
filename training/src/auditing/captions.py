import re
from collections import Counter

# Count mentions per caption, without inferring jewellery materials from pixels.
TERMS = {
    "style": "hoop stud jhumka drop dangle huggie chandelier",
    "metal appearance": "gold silver rose-gold platinum",
    "colour": "red green blue black white pink purple yellow clear turquoise",
    "motif": "flower heart butterfly leaf star peacock",
    "shape": "round circular oval square teardrop triangle diamond",
    "texture": "smooth engraved textured polished filigree",
    "component": "bead stone pearl chain pendant charm",
    "placement": "upper lower centre edge bottom top dangling",
    "count": "one single two three double triple",
}
ALIASES = {"leaf": "leaf|leaves", "flower": "flowers?|floral", "centre": "cent(?:re|er)s?",
           "rose-gold": "rose[ -]gold", "dangle": "dangles?|dangling", "triangle": "triangles?|triangular"}
PATTERNS = {term: re.compile(r"\b(?:" + ALIASES.get(term, term + "s?") + r")\b", re.I)
            for terms in TERMS.values() for term in terms.split()}


def analyse(rows):
    counts = Counter(r["text"] for r in rows)
    training = {r["text"] for r in rows if r["split"] == "train"}
    vocabulary = Counter()
    for row in rows:
        text = row["text"]
        words = re.findall(r"[a-z]+", text.lower())
        vocabulary.update(words)
        row.update(words=len(words), repetitions=counts[text],
                   attributes=[key for key, pat in PATTERNS.items() if pat.search(text)])
        if len(words) < 8 or len(row["attributes"]) < 2:
            row["flags"].append("sparse_description")
        if counts[text] > 1:
            row["flags"].append("repeated_caption")
        if row["split"] == "validation" and text in training:
            row["flags"].append("caption_overlap")
    return vocabulary


def distribution(rows):
    for category, terms in TERMS.items():
        for term in terms.split():
            yield dict(category=category, term=term, count=sum(term in r["attributes"] for r in rows))
    for combo in ("green heart hoop", "gold flower stud", "red bead jhumka"):
        yield dict(category="combination", term=combo,
                   count=sum(set(combo.split()).issubset(r["attributes"]) for r in rows))
