import deepinv as dinv
import torch
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "FISTA-TV (L2)"
    parameters = {"lambda_tv": [0.009]}

    def set_objective(self, train_dataset=None, physics=None):
        device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
        self.model = dinv.optim.FISTA(
            data_fidelity=dinv.optim.L2(),
            prior=dinv.optim.TVPrior(n_it_max=20, def_crit=1e-4),
            lambda_reg=self.lambda_tv,
            stepsize=0.95,
            max_iter=30,
            early_stop=False,
        ).to(device)
        self.model.device = device

    def run(self, _):
        pass

    def get_result(self):
        return {"model": self.model}
