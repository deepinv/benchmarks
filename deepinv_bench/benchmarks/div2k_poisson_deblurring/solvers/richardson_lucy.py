import deepinv as dinv
import torch
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "Richardson-Lucy"
    parameters = {"n_iter": [5]}

    def set_objective(self, train_dataset=None, physics=None):
        device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
        gain = float(physics.noise_model.gain)
        self.model = dinv.optim.MLEM(
            data_fidelity=dinv.optim.PoissonLikelihood(gain=gain, denormalize=True),
            max_iter=self.n_iter,
            early_stop=False,
        ).to(device)
        self.model.device = device

    def run(self, _):
        pass

    def get_result(self):
        return {"model": self.model}
