PROMPT = """Inspect both earrings and return exactly one JSON object without markdown.
Use short English strings for the first five fields and a complete sentence for caption.
{"tone":"","style":"","top":"","middle":"","bottom":"","caption":""}
Record the visible metal tone and overall silhouette. Use hoop only when the
main body forms a hoop. A small connecting ring or wire hook is not a hoop.
For each visible region record the part, outline, surface pattern and colour
where clear. Leave absent or uncertain regions empty. For a compact design
describe the centre and surrounding shapes in middle.
Trace each earring from its highest point to its lowest point. Verify which
parts hang freely and which form the main outline. Record distinctive colours
with their actual parts. Count only clearly separated elements per earring.
Describe appearance only. Use gold-tone or silver-tone for metallic colours.
Describe accents by colour, shape and sheen. Never claim a metal, purity,
gemstone identity, pearl, enamel, fastening method or symbolic meaning.
Write one natural English sentence beginning "A pair of" and ending with a
period. Include earrings and describe the silhouette and the most distinctive
visible features in your own words. Preserve the colours and positions of
those features. Use only details supported by the photo and your observations.
Aim for 18–30 words. Omit uncertain details and avoid padding."""

RETRY = """Inspect the same photo again. Return the complete JSON object.
Correct these issues: {issues}.
Recheck each feature against the photo. Keep verified colours, positions
and counts. Describe unknown materials by appearance. Keep the caption
concise and include only details you can verify."""
