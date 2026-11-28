# How linearity and leniency are calculated

Expressive range analysis shows how one checkpoint's generated levels are
distributed along selected design dimensions. Each level with defined linearity
contributes one point, with linearity on the x-axis and leniency on the y-axis.
Both scores use the **16×176 generated tiles**, without the predicted occupancy
path or the start and finish padding used in the A* simulation.
[Smith and Whitehead, 2010, §4](https://www.pcgworkshop.com/archive/smith2010analyzing.pdf#page=5)

## Linearity

For each column, take the highest tile among `X`, `#`, `%`, `t`, and `T`.
These symbols represent solid ground or blocks, mushroom platforms, and pipes.
Measure the height as the distance from the bottom row in tiles. Skip columns
without any of these tiles and keep the original column numbers for the
remaining points. For example, if column 8 has no terrain, the fit still
treats columns 7 and 9 as two columns apart.
[Tile codebook](../../datasets/fun-study-dataset-analysis/PREPROCESSING.md#tile-and-path-encoding)

Fit an ordinary least-squares line to the column numbers and their heights.
For each point, compute the absolute vertical distance between the observed
height and the fitted line. **Linearity is the negative mean of these
distances**, measured in tiles. A horizontal or steadily sloped straight
profile scores 0. A rougher profile gives a more negative score. Fewer than
three terrain columns give an undefined score because two points always fit
a line. Those samples retain their raw leniency and counts in the CSV.
[Shaker et al., 2012, §V.A](https://archive.alvb.in/msc/04_infoea/seminar/papers/Mario_GE.pdf#page=5)

## Leniency

The raw weighted score is

`mushroom_blocks - enemy_tiles - 0.5 × flower_pipes - 0.5 × gap_columns`.

| Feature | Counting rule | Weight |
|---|---|---:|
| Mushroom block | Each `@` or `U` tile | +1 |
| Enemy | Each `g`, `k`, `r`, `K`, `R`, or `y` tile | −1 |
| Flower pipe | One per pipe whose head contains a `T` tile | −0.5 |
| Ground gap | Each column whose two bottom rows both lack `X` and `#` | −0.5 |

Pipe heads are grouped as in the project renderer. Scan from top to bottom
and left to right. An unvisited `t` or `T` starts a new pipe head. Pair it with
the right neighbor if that cell is an unvisited pipe tile on the same row.
Mark the contiguous pipe tiles below each head cell as visited. This counts
a two-column flower pipe once and ignores `T` tiles that only occur in its body.
[Renderer](../../datasets/fun-study-dataset-analysis/encoding_to_level_image.py#L124)

Higher leniency means a more forgiving layout under this scoring rule. All
other tiles contribute zero, including coins, ordinary pipes, and extra lives.
A ground gap can have a platform above it. This rule measures the absence of
bottom ground while the separate A* evaluator measures whether the course can
be cleared. The CSV and graph use the weighted sum directly, in points per
generated level.

The enemy, power-up, and flower-pipe weights follow Mario leniency work by
Shaker et al. The per-column gap rule charges a wider gap proportionally more
and draws on later work that weights gaps by their length or scores individual
gap columns.
[Shaker et al., 2012, §V.C](https://archive.alvb.in/msc/04_infoea/seminar/papers/Mario_GE.pdf#page=6)
[Snodgrass et al., 2017, §4.4](https://cdn.aaai.org/ojs/12930/12930-52-16447-1-2-20201228.pdf#page=4)
[Biemer et al., 2021, §5.1](https://bi3mer.github.io/pdf/2021_gram_elites.pdf#page=4)
