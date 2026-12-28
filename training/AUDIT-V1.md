# RingFIR V1 audit and V2 priorities

Reproduce with `python audit.py --stage all` from `training/` using
[the audit setup](README.md#audit-the-dataset-before-changing-it).
The local dataset matched the ordered V1 fingerprint in [versions.json](../versions.json).
The checks covered 2,450 training and 129 validation examples.

## Caption evidence

All 2,579 images decoded. Every row had a caption and an image, with no
unreferenced images. There were 1,925 distinct captions. Of the 2,579 rows,
1,053 shared their wording with another row. For 53 of 129 validation
images the exact caption also appeared in training.

The most frequent caption, “A pair of gold-tone earrings with flower drops.”,
covered 15 photos. A visual spot check found distinct placements.

- `030_097.png` has small flowers at both ends of an open frame.
- `038_079.png` has five heart-shaped petals above a dangling diamond shape.
- `043_011.png` has a flower above several chains.

Review repeated captions for missing distinctions, including the position,
count and colour of parts. Preserve accurate repeated captions. The sparse
description heuristic flagged 417 rows, including designs described with
words outside the detector's vocabulary.

Gold appeared in 2,577 captions, hoop in 77 and black in one. None mentioned
green, heart and hoop together. Three mentioned red, bead and jhumka together.
These counts describe caption vocabulary. Inspect related image groups for
unlabelled attributes before sourcing new examples.

## Duplicate and split review

No two files matched by bytes or decoded RGB pixels. A perceptual hash
distance of six or less flagged 1,653 pairs involving 910 images. Of these,
135 pairs span the splits and involve 47 distinct validation images.
This is a screening count. For example, `020_012.png` and `030_080.png`
have similar framing but clearly different shapes.

The two closest matches by thumbnail RGB difference are both within training.

| Pair | Mean absolute difference (0–255) | Review |
| --- | ---: | --- |
| 044_029.png and 044_030.png | 0.119 | Nearly identical. One caption mentions chains, the other stacked circles. Check the red teardrops and green centres. |
| 020_015.png and 028_056.png | 0.198 | Nearly identical leaf earrings with identical captions. Check the original resolution and retain the better view if equivalent. |

Assign confirmed variants a common design ID before resplitting V2. Keep a
record of any excluded filenames and reasons. Do not discard candidates just
because they have similar silhouettes or backgrounds.

## Image and caption alignment

CLIP produced a mean paired cosine similarity of 0.3422. The longest caption
used 30 of 77 tokens. Truncation did not explain any low scores. The 16
visual clusters contained 103–251 photos each. Sample from every cluster
during review because a similarity ranking alone can miss systematic errors.

The closest cross-split CLIP pair, `030_090.png` and `030_097.png`, scored
0.981. The flower and frame shapes visibly differ. Review related families
even when the photos are distinct.

Among the lowest-scoring examples, `011_043.png` shows a twist of clear
stones along a gold-tone band. Its caption only describes overlapping leaves.
In contrast, `035_019.png` is correctly described as yellow birds despite
its low score. A low score alone should never trigger removal.

SmolVLM reviewed the 12 lowest scores. For `032_045.png` its suggestion
mentioned shine and gold but omitted the layered shape. Keep suggestions
as supporting evidence and validate edits against the photos.

## Recommended V2 sequence

1. Confirm near duplicates and assign design families before choosing splits.
2. Pilot a caption guide on a sample from each cluster and the difficult cases.
   Specify the base shape, motif, colour, count and placement when visible.
3. Correct confirmed omissions, then collect examples for remaining gaps.
4. Freeze a family-disjoint test set. Compare V1 and V2 with identical prompts
   and seeds, scoring placement, count and colour separately.

## First V2 duplicate review

[Pair decisions](review/v1-pairs.csv) cover the six distinct nearest-neighbour
pairs with CLIP cosine similarity at least 0.99. All are in training.
After visual comparison, the two proposed exclusions also had mean absolute
RGB differences below 0.5 on the original 512 × 512 grid (0–255 scale).
Keep both members of each remaining pair together in future splits.
These decisions are provisional. See the separate cross-split review below.

## Cross-split review

[Pair decisions](review/v1-cross-split.csv) cover 135 perceptual candidates
and the closest training neighbour for each of 129 validation photos.
Three pairs appeared in both lists. The assistant visually screened all
261 distinct thumbnail pairs. No clear duplicate was evident. Similar
structure and component placement warranted grouping 16 pairs into 13
provisional families. The other 245 pairs appeared distinct at thumbnail
size. This screening cannot rule out other related designs.

The local proposed split keeps all 129 validation rows and moves 15
training relatives into validation, leaving 2,433 training and 144 validation
rows. It preserves the V1 split label separately. The existing training
loader still uses the original split. The 15 moved photos were seen by V1,
so exclude them from any held-out V1 comparison. Use a fresh family-disjoint
test set for the final comparison.
