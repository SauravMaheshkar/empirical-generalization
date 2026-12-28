Reproduces the main result of Keskar et al., *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima* (ICLR 2017, [arXiv:1609.04836](https://arxiv.org/abs/1609.04836), [original code](https://github.com/keskarnitish/large-batch-training)): large batches generalize worse and end in sharper minima. It uses the paper's C1 network, a small convnet, on CIFAR-10.

Plots, weights of every run and a script that draws the plots are a Hugging Face Space [SauravMaheshkar/large-batch-training-sharp-minima](https://huggingface.co/spaces/SauravMaheshkar/large-batch-training-sharp-minima). More details are in a [accompanying blogpost](https://saurav.page/posts/large-batch-training-leads-to-sharper-minima/).

## Results

Mean ± std over 5 seeds, trained until the training loss stops improving. The authors never released their sharpness code, so its absolute values may differ.

<!-- prettier-ignore -->
| | 256, paper | 256, ours | 5000, paper | 5000, ours |
| :-: | :-: | :-: | :-: | :-: |
| Train accuracy (%) | 99.89 ± 0.02 | 99.88 ± 0.09 | 99.66 ± 0.2 | 99.94 ± 0.05 |
| Test accuracy (%) | 80.04 ± 0.12 | 80.09 ± 0.15 | 77.26 ± 0.42 | 77.01 ± 0.35 |
| Sharpness, full space, ε=1e-3 | 28.58 ± 3.13 | 12.44 ± 6.26 | 707.23 ± 43.04 | 913.39 ± 27.37 |
| Sharpness, full space, ε=5e-4 | 7.08 ± 0.88 | 2.40 ± 1.37 | 227.31 ± 23.23 | 232.48 ± 26.91 |
| Sharpness, random subspace, ε=1e-3 | 2.18 ± 0.23 | 12.44 ± 8.27 | 137.25 ± 21.60 | 315.08 ± 60.53 |
| Sharpness, random subspace, ε=5e-4 | 0.71 ± 0.15 | 2.39 ± 1.99 | 29.50 ± 7.48 | 98.31 ± 18.46 |
| Distance from the initial weights | | 134.15 ± 14.88 | | 36.93 ± 1.22 |

One run per batch size, seed 0, 100 epochs, sharpness in the full space:

<!-- prettier-ignore -->
| Batch size | Test accuracy (%) | Mean of last 20 epochs (%) | Sharpness, ε=1e-3 | Sharpness, ε=5e-4 | Distance from the initial weights |
| :-: | :-: | :-: | :-: | :-: | :-: |
| 128 | 80.87 | 80.94 | 1.13 | 0.24 | 253.74 |
| 256 | 80.57 | 80.45 | 3.30 | 0.50 | 176.12 |
| 512 | 80.24 | 80.07 | 13.06 | 1.41 | 121.02 |
| 1000 | 78.75 | 78.94 | 95.58 | 13.13 | 84.33 |
| 2000 | 79.08 | 78.69 | 279.84 | 34.70 | 59.62 |
| 3000 | 77.57 | 77.77 | 638.25 | 109.80 | 49.82 |
| 4000 | 78.05 | 77.47 | 750.01 | 153.24 | 44.56 |
| 5000 | 76.60 | 77.32 | 684.63 | 294.23 | 39.53 |

As in the paper's Figure 4(b), accuracy drops after a batch size of about 500 and sharpness climbs until about 3000. The bumps in the final accuracy are noise: it moves by 0.2 to 0.3 points from epoch to epoch, and its mean over the last 20 epochs falls at every step up in batch size.
