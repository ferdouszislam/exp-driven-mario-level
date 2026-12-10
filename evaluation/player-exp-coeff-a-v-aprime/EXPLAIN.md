# How the paired metrics are calculated

Each successful comparison supplies a preferred source level A and its generated
level A-prime. Both encodings use the collection's shared codebook.

## Terrain metrics

**Linearity** is the negative mean absolute vertical deviation from a line fitted
to the highest terrain tile in each occupied column. Fewer than three terrain
columns give an undefined score. **Leniency** is the weighted sum of mushroom
blocks, enemy tiles, flower pipes, and gap columns. Both use the same scoring
rules as the expressive range evaluator.
[Linearity and leniency definitions](../diversity-era-linearity-leniency/EXPLAIN.md)

## Player y-position metrics

Each occupied cell in the saved path mask contributes one y-position. The
position is its zero-based tile row, with row 0 at the top and row 15 at the
bottom. Multiple occupied cells in the same row each contribute to the mean and
population standard deviation. For example, the three occupied rows 8, 10, and
12 produce a mean of 10 and a population standard deviation of about 1.63 tiles.
An empty path gives two undefined values.

A supplies the recorded player's path encoded as occupied cells. A-prime
supplies the model's predicted occupancy mask. These masks preserve which cells
were marked and discard visit counts and durations.
[Path encoding](../../datasets/fun-study-dataset-analysis/PREPROCESSING.md#tile-and-path-encoding)

## Pearson correlation

For each metric, a comparison contributes its A and A-prime values when both are
defined. Pearson's r measures the linear association between those two series
across comparisons. Values closer to +1 indicate that higher values on A tend
to accompany higher values on A-prime. Values closer to −1 indicate an inverse
association.

Each result includes the number of pairs used. The status is `defined` when a
coefficient can be calculated, `insufficient_pairs` when fewer than two pairs
are usable, or `constant_values` when either series is constant. An undefined
coefficient is saved as `null`.
