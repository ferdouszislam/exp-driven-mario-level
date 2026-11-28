# How novelty is calculated

Each saved encoding is decoded into a 16-row by 176-column grid of tile symbols
using its own codebook. The comparison uses only the geometry channels at all
2,816 positions, including empty tiles.

For each generated sample, count the positions where its tile differs from the
tile at the same position in a training grid. Divide by 2,816 to get the
normalized Hamming distance for that pair. Keep the smallest distance across
the training grids, then average those minima across the generated samples.

For example, suppose two generated levels have 0 and 28 mismatched tiles against
their respective closest training levels. Their novelty score is
`(0/2816 + 28/2816) / 2 = 14/2816`, about 0.00497. An exact training match
contributes zero. A generated level contributes one only if every tile differs
from every training grid at the corresponding position.

Each generated sample contributes once to the mean. Repeated training grids
can tie for the minimum without changing the score. For a tie, the CSV lists
the first matching encoding in alphabetical order by dataset-relative path.
