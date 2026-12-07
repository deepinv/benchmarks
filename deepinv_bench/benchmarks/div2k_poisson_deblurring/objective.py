from benchopt import BaseObjective

import torch
import deepinv as dinv
from torch.utils.data import DataLoader


class Objective(BaseObjective):
    name = "DIV2K Poisson Deblurring"

    url = (
        "https://github.com/deepinv/benchmarks/tree/main/deepinv_bench/benchmarks/"
        "div2k_poisson_deblurring"
    )

    requirements = ["deepinv", "datasets"]

    # Minimal version of benchopt required to run this benchmark.
    # Bump it up if the benchmark depends on a new feature of benchopt.
    min_benchopt_version = "1.8"

    # Deactivate multiple runs for each solver
    sampling_strategy = "run_once"

    def set_data(self, dataset, physics):
        self.dataset = dataset
        self.physics = physics

    def evaluate_result(self, model):
        device = getattr(model, "device", None) or "cpu"
        self.physics = self.physics.to(device)
        # Replay the same Poisson draws for each solver on this device.
        self.physics.noise_model.rng = torch.Generator(device=device).manual_seed(0)

        metrics = [
            dinv.loss.PSNR(center_crop=-16, norm_inputs="clip"),
            dinv.loss.SSIM(center_crop=-16, norm_inputs="clip"),
            dinv.loss.LPIPS(device=device, center_crop=-16, norm_inputs="clip"),
        ]
        results = dinv.test(
            model,
            DataLoader(self.dataset),
            self.physics,
            online_measurements=True,
            device=device,
            metrics=metrics,
            compare_no_learning=False,
        )

        return results

    def get_one_result(self):
        class DummyModel:
            def eval(self):
                pass

            def __call__(self, x, physics=None):
                return physics.A_adjoint(x)

        return dict(model=DummyModel())

    def get_objective(self):
        return dict(
            train_dataset=self.dataset,
            physics=self.physics,
        )
