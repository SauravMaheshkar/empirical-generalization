import itertools

import pytest
import torch
from jaxtyping import Float
from large_batch import (
    DEVICE,
    EPSILONS,
    Dataset,
    Space,
    convnet,
    evaluate,
    random_blocks,
    sharpness,
)
from torch import Tensor, nn
from torch.nn import functional as F


class Bias(nn.Module):
    def __init__(self, values: Float[Tensor, " n"]) -> None:
        super().__init__()
        self.values = nn.Parameter(values.to(DEVICE))

    def forward(self, images: Float[Tensor, "b 3 32 32"]) -> Float[Tensor, "b 10"]:
        return self.values.view(-1, 10).mean(0).expand(len(images), -1)


@pytest.fixture
def dataset() -> Dataset:
    generator = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (64, 3, 32, 32), dtype=torch.uint8, generator=generator)
    return Dataset(images.to(DEVICE), torch.randint(0, 10, (64,), generator=generator).to(DEVICE))


# C1 written out from the authors' Keras code. The loss changes with the chunk size because
# BatchNorm normalises over the chunk.
@pytest.mark.parametrize("chunk", [16, 32, 64])
def test_loss_matches_c1_written_by_hand(dataset: Dataset, chunk: int) -> None:
    model = convnet(0)
    weights = [p.detach() for p in model.parameters()]
    assert sum(w.numel() for w in weights) == 1_757_834

    losses, correct = [], 0
    for images, labels in zip(
        dataset.images.split(chunk), dataset.labels.split(chunk), strict=True
    ):
        x, layers = images.float() / 255, iter(weights)
        for layer in range(4):
            if layer < 2:
                x = F.conv2d(x, next(layers), next(layers), stride=1, padding=2)
            else:
                x = x.flatten(1) @ next(layers).T + next(layers)
            axes = (0, 2, 3) if layer < 2 else (0,)
            shape = (1, -1, 1, 1) if layer < 2 else (1, -1)
            variance, mean = torch.var_mean(x, axes, correction=0, keepdim=True)
            x = (x - mean) / (variance + 1e-5).sqrt()
            x = (x * next(layers).view(shape) + next(layers).view(shape)).clamp(min=0)
            if layer < 2:
                x = F.max_pool2d(F.pad(x, (1, 1, 1, 1), value=-torch.inf), 3, stride=2)
        log_p = (x @ next(layers).T + next(layers)).log_softmax(-1)
        losses.append(-log_p[range(chunk), labels].mean().item())
        correct += (log_p.argmax(-1) == labels).sum().item()

    loss, accuracy = evaluate(model, dataset, chunk)
    assert loss == pytest.approx(sum(losses) / len(losses), rel=1e-4)
    assert accuracy == pytest.approx(correct / 64)


# With only a bias the loss is convex, so its maximum over the box is at a corner, and there are
# few enough to try them all. Averaging copies of the bias keeps that maximum but spreads the
# gradient over a million weights, C1's size, where a search that isn't scaled never moves.
@pytest.mark.parametrize(("space", "copies"), [("full", 100_000), ("random", 1)])
@pytest.mark.parametrize("scale", [0.0, 1.0, 5.0])
def test_sharpness_finds_the_highest_corner_of_the_box(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, space: Space, copies: int, scale: float
) -> None:
    monkeypatch.setattr("large_batch.SUBSPACE", 3)
    monkeypatch.setattr("large_batch.SUBSPACE_ROWS", 4)
    bias = scale * torch.randn(10, generator=torch.Generator().manual_seed(1))
    basis = torch.eye(10).double()
    if space == "random":
        basis = torch.cat([block for _, block in random_blocks(0, 10, DEVICE)]).cpu().double()
        assert len(basis.unique(dim=0)) == 10
    box = (torch.linalg.pinv(basis) @ bias.double()).abs() + 1
    signs = torch.tensor(list(itertools.product((-1.0, 1.0), repeat=len(box)))).double()

    def loss(logits: Float[Tensor, "k 10"]) -> Float[Tensor, " k"]:
        return -logits.log_softmax(-1)[:, dataset.labels.cpu()].mean(-1)

    start = loss(bias.double()[None])
    exact = [
        (100 * (loss(bias + epsilon * signs * box @ basis.T).max() - start) / (1 + start)).item()
        for epsilon in EPSILONS
    ]
    found = sharpness(Bias(bias.repeat(copies)), dataset, 32, space, 0)
    assert found == pytest.approx(exact, rel=0.02)
