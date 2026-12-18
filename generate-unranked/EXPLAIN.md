# How new levels are generated

The script uses the prior-sampling code from the training project’s generator.
Its inputs are a saved checkpoint and the number of levels to draw.
[Training generator](../model-training/concat-latent-space/generate_levels.py) · [Shared generation and rendering](../model-training/concat-latent-space/reconstruction_previews.py)

1. **Restore the model.** The checkpoint’s architecture metadata identifies
   the matching local model definition and its latent dimension. The script
   checks that the saved weights match the model and uses the channel codebook
   stored in the checkpoint.
2. **Draw a latent vector for each level.** A seeded PyTorch CPU generator
   draws independent 32-bit floating-point values from the standard normal
   distribution, with mean 0 and variance 1. Each vector contains the number
   of values specified by the checkpoint’s latent dimension, which is 32 for
   the `epoch_085.pt` example. The generation seed is the saved training seed
   plus 3, modulo `2**32`, as in the training generator.
3. **Decode the vectors.** The CNN-VAE decoder processes up to 32 vectors at a
   time in evaluation mode with gradient tracking disabled. For each cell,
   the generation code picks the highest-scoring of 21 tile channels. Softmax
   variants use tile probabilities for this step. The independent path channel
   is set to 1 at a predicted probability of 0.5 or higher.
4. **Save each sample.** The binary encoding has shape `(22, 16, 176)` in
   channel, row, column order. The renderer uses the checkpoint’s codebook
   and the game sprites to make a PNG, with black X marks on predicted path
   cells. The script saves the encoding and the original latent vector as
   separate NumPy files.

Sample numbers record the order of the latent draws.
