# How the first convolution observations work

## What goes into the convolution

The evaluator randomly selects five distinct pairs of level IDs. It treats a
folder listing A then B and a folder listing B then A as the same pair for
sampling. When a pair repeats, the first folder in sorted folder-name order
supplies its two encodings. The order in that folder's `ranking.txt` sets the A
and B labels. The evaluator runs the convolution independently on each level.

Each level encoding has shape `(22, 16, 176)` in channel, row, column order.
At a given tile position, one of the first 21 channels identifies the tile
type. The last channel marks positions along the recorded player path.

## How the evaluator finds each filter's maximum

The first convolution of each selected model has 32 learned filters. Each
filter reads all 22 input channels over a `4 × 4` window. At each window
position, the filter multiplies the `22 × 4 × 4` input values by its weights,
sums those products, and adds its bias. Its responses form one output channel.

The layer moves the window two tile positions at a time and uses one cell of
zero padding on each edge. The result for one level has shape `(32, 8, 88)`.
For each of the 32 output channels, the evaluator searches its `8 × 88` grid
for the largest signed value directly after the convolution, before
normalization and activation. An exact tie goes to the earliest row and then the
earliest column. This produces 32 maxima per level.

## How the output coordinates locate the patch

The output channel identifies the filter. The output row and column identify
the window position. All indices start at zero. For the selected models, the
top-left corner of the input window is calculated as follows.

```text
first input row    = 2 × output row    − 1
first input column = 2 × output column − 1
```

The factor of two comes from the stride. Subtracting one accounts for the
padding. The window includes four consecutive input rows and four consecutive
input columns from that corner. The PNG outlines these windows on the full
preprocessed level image. Each colored square outlines one distinct window.
Filters that peak at the same position share that outline. The part of a
square outside the level represents padding, where the filter reads zeros
in all 22 channels.

## Worked example

In the M2 epoch 124 run with seed 7, `pair_01.png` shows `Runner-86` as A and
`Collector-50` as B. The table below gives the underlying coordinates and
responses for two filters per level that share an outline in the image.
[View the generated PNG](results/m2_softmax_wpenalty_staged_linear_kl_e124-train-seed-7/pair_01.png).

| Level | Filter | Output row | Output column | Raw response (rounded) | Input rows | Input columns |
|---|---:|---:|---:|---:|---|---|
| A (`Runner-86`) | 0 | 6 | 53 | 0.4694691 | 11–14 | 105–108 |
| A (`Runner-86`) | 12 | 6 | 53 | 0.4183849 | 11–14 | 105–108 |
| B (`Collector-50`) | 0 | 7 | 2 | 0.4757125 | 13–16 | 3–6 |
| B (`Collector-50`) | 2 | 7 | 2 | 0.4438744 | 13–16 | 3–6 |

For B, `2 × 7 − 1 = 13` gives the first input row, and `2 × 2 − 1 = 3` gives
the first input column. The window covers rows `13, 14, 15, 16` and columns
`3, 4, 5, 6`. Row `16` lies immediately below the last level row, so it reads
zero padding. Filters 0 and 2 share the outline and have different raw
responses because they use different weights and biases.
