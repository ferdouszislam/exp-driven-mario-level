# How ranked levels are generated

1. **Read the original preference.** In each pair folder, the first ID in
   `ranking.txt` is `A`, and the second is `B`. The script processes that
   comparison once. The reverse example used in training is constructed by
   the training loader. [Comparison loader](../model-training/concat-latent-space/data.py)
2. **Sample a reference latent for `B`.** Restore the model in evaluation
   mode and freeze its weights. The encoder gives a mean and log variance for
   `B`. Sample from that Gaussian once and use the same $z_B$ for all
   screening and optimization steps for the pair.
3. **Find a starting latent $z_0$ for `A'`.** Draw `--n-latent` candidates
   from the standard normal prior. Compare each candidate to $z_B$ with
   the FC tail in that order. Apply sigmoid to the output logit to obtain the
   preference score. Draw another batch if all scores are at or below the
   threshold. Use the highest-scoring candidate from the first batch to pass.
   If no batch qualifies within `--max-batches`, write the pair's failure
   details to `sample.json` and continue with the next pair.
   [Unranked prior sampling](../generate-unranked/EXPLAIN.md)
4. **Update the accepted candidate.** Compute binary cross-entropy with
   logits using the class label `1`, which represents `A' > B`. Adam updates
   only the candidate latent. The starting point $z_0$ stays fixed for the
   distance check.
5. **Project each update into the radius.** For a proposed latent $z$, let
   $\Delta=z-z_0$ and $d=\lVert\Delta\rVert_2$. If $d>r$, replace
   $z$ with $z_0+(r/d)\Delta$. This keeps the direction of the move and
   sets the distance from $z_0$ to exactly $r$, up to floating-point
   precision. If $d\le r$, keep the proposed update. Score the latent
   after this check and start the next Adam step from that point.
6. **Decode the strongest candidate.** Compare the starting point and all
   checked updates. The highest logit corresponds to the sigmoid score
   closest to 1. Decode the winning latent and render it together with the
   two source levels. [Shared decoding and rendering](../model-training/concat-latent-space/reconstruction_previews.py)

The prior draws use a standard normal distribution. Selecting them by model
score and optimizing them weights the output set toward the checkpoint’s
learned preferences. The radius limits movement around each accepted draw.
The saved scores record the model’s preference predictions for the fixed
reference latent. Level playability and human preference are separate
measurements.

For each split, the script adds an offset derived from the input folder’s
name to the base seed. The posterior seed adds `2` to that value, and the
prior seed adds `3`, both modulo `2**32`. The split manifest records both
seeds and the inference device. The prior draws use a dedicated CPU random
generator, and the encoder posterior is sampled on the inference device.
