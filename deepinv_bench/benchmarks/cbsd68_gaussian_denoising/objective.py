from benchopt import BaseObjective

import deepinv as dinv
from torch.utils.data import DataLoader


class Objective(BaseObjective):
    name = "CBSD68 gaussian denoising"

    url = (
        "https://github.com/deep-inverse/benchmarks/deepinv_bench/benchmarks/"
        "cbsd68_gaussian_denoising"
    )

    # Pin the pthreads OpenBLAS build so conda's libomp is never loaded;
    # it clashes with torch's bundled libomp on macOS.
    requirements = [
        "libopenblas=*=*pthreads*",
        "pip::deepinv[dataset,denoisers,physics]",
        "datasets",
    ]

    # Minimal version of benchopt required to run this benchmark.
    # Bump it up if the benchmark depends on a new feature of benchopt.
    min_benchopt_version = "1.8"

    # Deactivate multiple runs for each solver
    sampling_strategy = "run_once"

    def set_data(self, dataset, physics):
        self.dataset = dataset
        self.physics = physics

    def evaluate_result(self, model):
        device = getattr(model, "device", "cpu")
        self.physics = self.physics.to(device)

        metrics = [
            dinv.loss.PSNR(),
            dinv.loss.LPIPS(device=device, norm_inputs="min_max"),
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
