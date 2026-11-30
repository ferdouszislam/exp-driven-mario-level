# How the expressive range plots work

Each figure shows two two-dimensional histograms side by side, one for A and
one for A-prime. Each level contributes once when both metrics for that figure
are defined. The histograms use the same axes and 20 by 20 bin grid, spanning
the pooled A and A-prime values. The shared color scale reports the number of
levels in each bin. A blank bin contains zero levels. Compare the positions
and spread of occupied bins to see how the two groups differ.

## Linearity and leniency

Linearity is the negative mean absolute deviation from a line fitted to the
highest terrain tile in each occupied column. Leniency is the weighted sum
of mushroom blocks, enemy tiles, flower pipes, and gap columns. A level needs
at least three occupied terrain columns for its linearity to be defined.
[Terrain scoring rules](../diversity-era-linearity-leniency/EXPLAIN.md)

## Player y-position

Each occupied path cell contributes its zero-based tile row, with row 0 at
the top. The two metrics summarize those rows using the mean and population
standard deviation. A uses the recorded player's occupancy, and A-prime
uses the model's predicted occupancy. An empty path gives two undefined
values. [Path scoring rules](../player-exp-coeff-a-v-aprime/EXPLAIN.md#player-y-position-metrics)

Undefined values exclude the affected level from that figure's histogram.
Each side's count reflects its own valid values, and the CSV retains every
successful pair. Failed generations are counted in the summary.
