import deepinv as dinv
import torch
from benchopt import BaseSolver


class ConditionedRAM(dinv.models.RAM):
    def __init__(self, sigma_conditioning, device):
        super().__init__(device=device, pretrained=True)
        self.sigma_conditioning = sigma_conditioning
        self.device = device

    def forward(self, y, physics, **kwargs):
        # A model-conditioning parameter, not Gaussian noise added to the data.
        # The true Poisson gain is still read from physics.noise_model.
        return super().forward(y, physics, sigma=self.sigma_conditioning)


class Solver(BaseSolver):
    name = "RAM"
    parameters = {"sigma_conditioning": [0.075]}

    def set_objective(self, train_dataset=None, physics=None):
        device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
        self.model = ConditionedRAM(self.sigma_conditioning, device)

    def run(self, _):
        pass

    def get_result(self):
        return {"model": self.model}
