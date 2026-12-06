from benchopt import BaseDataset
from benchopt.config import get_data_path

import deepinv as dinv
from torchvision import transforms
from deepinv.datasets import DIV2K
from deepinv.physics import (
    Blur,
    PoissonNoise,
)
from deepinv.physics.functional import gaussian_blur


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
        root = get_data_path("DIV2K")
        transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
            ]
        )
        dataset = DIV2K(root, mode="val", download=True, transform=transform)
        if self.debug:
            dataset = dinv.torch.utils.data.Subset(dataset, [0, 1, 2])

        return dict(
            dataset=dataset,
            physics=Blur(
                filter=gaussian_blur(psf_size=(15, 15), sigma=self.sigma_blur),
                padding=self.padding,
                noise_model=PoissonNoise(gain=1 / self.peak, normalize=True),
            ),
        )
