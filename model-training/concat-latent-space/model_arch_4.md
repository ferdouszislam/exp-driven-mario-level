# CNN-VAE and pairwise preference architecture 4

The model uses one shared encoder and decoder for both playthroughs. Each input has shape `(batch, 22, 16, 176)` in channels-first order. Channels 0–20 encode the tile type and channel 21 encodes player-path occupancy. The 176 columns come from cropping the first 16 columns of the 192-column source.

Both the encoder convolutions and the decoder transposed convolutions use a `4 × 4` kernel, stride 2, and padding 1. [PyTorch implementation](model_arch_4_softmax_weighted/model.py)

## Encoder

| Layer | Output per playthrough |
|---|---|
| Conv2d, 22 → 32 channels | `(32, 8, 88)` |
| Conv2d, 32 → 64 channels | `(64, 4, 44)` |
| Conv2d, 64 → 128 channels | `(128, 2, 22)` |
| Conv2d, 128 → 128 channels | `(128, 1, 11)` |
| Flatten and linear hidden layer | `1408 → 128` |
| Two linear Gaussian heads | `128 → 32` each |

Each encoder convolution is followed by BatchNorm2d and ReLU. The 128-unit hidden layer also uses ReLU. The Gaussian heads produce the mean `μ` and log variance `log_var`. The VAE samples a 32-dimensional latent vector with `z = μ + exp(0.5 × log_var) × ε`, where `ε` is standard normal noise.

## Decoder

| Layer | Output per playthrough |
|---|---|
| Linear projection and reshape | `32 → 1408 → (128, 1, 11)` |
| ConvTranspose2d, 128 → 128 channels | `(128, 2, 22)` |
| ConvTranspose2d, 128 → 64 channels | `(64, 4, 44)` |
| ConvTranspose2d, 64 → 32 channels | `(32, 8, 88)` |
| ConvTranspose2d, 32 → 22 channels | `(22, 16, 176)` |

BatchNorm2d and ReLU follow the first three transposed convolutions. The BatchNorm2d layers in the encoder and decoder learn one scale and bias per channel. They normalize each channel over batch and spatial positions in training and use running statistics in evaluation.

The final transposed convolution produces 22 raw logits per cell. To return probabilities, `decode_probabilities` applies softmax across tile channels 0–20 and sigmoid independently to the path channel.

## Pairwise FC tail

The tail concatenates the two 32-dimensional latent vectors in order, `concat(z_A, z_B)`. The resulting 64 features pass through linear layers of size `64 → 64 → 32 → 1`, with ReLU after each of the two hidden layers. Dropout with probability `0.2` follows each of the two hidden FC activations. PyTorch disables both dropout layers in evaluation mode.

The final layer returns one raw logit per ordered pair. Applying sigmoid gives the model's predicted probability that playthrough A is preferred to B.

## Trainable parameters

| Component | Parameters |
|---|---:|
| Shared encoder, including Gaussian heads | 626,912 |
| Shared decoder | 484,406 |
| Pairwise FC tail | 6,273 |
| **Total** | **1,117,591** |
