PROMPT = """Inspect both earrings and return exactly one JSON object without markdown.
Use short English strings for the first five fields and a complete sentence for caption.
{"tone":"","style":"","top":"","middle":"","bottom":"","caption":""}
Record the visible metal tone and overall silhouette. Use hoop only when the
main body forms a hoop. A small connecting ring or wire hook is not a hoop.
For each visible region record the part, outline, surface pattern and colour
where clear. Leave absent or uncertain regions empty. For a compact design
describe the centre and surrounding shapes in middle.
Before writing, check the silhouette and each decoration against the photo.
Is it inset, attached along a rim or hanging below? Distinguish the top,
centre and lower edge. Count only clearly separate matching parts per earring.
Describe visible geometry without guessing objects, animals or cultural symbols.
Use gold-tone, silver-tone, clear stones or white beads. Never infer gemstone
identity, pearls, enamel, purity, fastening or setting methods.
Write one natural 18–30 word caption beginning "A pair of" and ending with
a period. Include earrings, the overall shape and two distinguishing details
when visible. Link each detail to its position using language such as
"above", "inside", "along the lower edge" or "surrounding". Use only recorded
details. Prefer a shorter accurate answer over invented details or padding."""

RETRY = """Inspect the photo again and return the entire JSON object afresh.
Review these issues in the first attempt: {issues}.
The first caption contained {words} words. Aim for 22 words. If too short,
look for visible contours, surface patterns and positions. If too long,
keep the most distinctive details. Check each colour and shape against the
image. Replace guessed materials or objects with plain visual descriptions.
Verify counts per earring and omit uncertain numbers. Never invent detail."""
