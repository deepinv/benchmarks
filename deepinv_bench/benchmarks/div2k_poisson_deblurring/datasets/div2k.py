import torch
from benchopt import BaseDataset
from benchopt.config import get_data_path
from deepinv.datasets import DIV2K
from deepinv.physics import Blur, PoissonNoise
from deepinv.physics.functional import gaussian_blur
from torch.utils.data import Dataset as TorchDataset
from torchvision import transforms


class PoissonPairs(TorchDataset):
    """Return fixed (clean image, measurement) pairs, sampled lazily on CPU."""

    def __init__(self, images, physics, seed):
        self.images = images
        self.physics = physics
        self.seed = seed

    def __len__(self):
        return len(self.images)

    @torch.no_grad()
    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        x = self.images[index]
        # Draw on CPU using a private generator seeded per sample, so the
        # measurement is independent of loader order and solver randomness.
        y = self.physics(x.unsqueeze(0), seed=self.seed + index).squeeze(0)
        return {"x": x, "y": y}


class Dataset(BaseDataset):
    name = "DIV2K"
    parameters = {
        "physics": ["Blur"],
        "noise": ["PoissonNoise"],
        "peak": [60],
        "sigma_blur": [2],
        "padding": ["circular"],
        "img_size": [256],
        "debug": [False],
    }

    test_parameters = {"debug": [True]}

    def get_data(self):
        images = DIV2K(
            get_data_path("DIV2K"),
            mode="val",
            download=True,
            transform=transforms.Compose(
                [
                    transforms.Resize((self.img_size, self.img_size)),
                    transforms.ToTensor(),
                ]
            ),
        )

        psf = gaussian_blur(psf_size=(15, 15), sigma=self.sigma_blur, device="cpu")
        gain = 1.0 / self.peak

        def make_physics(rng=None):
            return Blur(
                filter=psf.clone(),
                padding=self.padding,
                noise_model=PoissonNoise(gain=gain, normalize=True, rng=rng),
            )

        # Keep the CPU acquisition operator separate: an objective may move
        # the solver-facing physics to another device during evaluation.
        pairs = PoissonPairs(
            images, make_physics(rng=torch.Generator(device="cpu")), seed=0
        )
        if self.debug:
            pairs = torch.utils.data.Subset(pairs, [0, 1, 2])

        return {"dataset": pairs, "physics": make_physics()}
