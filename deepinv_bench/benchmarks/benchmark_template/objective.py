from benchopt import BaseObjective

import deepinv as dinv
from torch.utils.data import DataLoader


class Objective(BaseObjective):
    # modify name of the benchmark
    name = "benchmark_name"

    url = (
        "https://github.com/deep-inverse/benchmarks/deepinv_bench/benchmarks/"
        "benchmark_template"
    )

    # Pin the pthreads OpenBLAS build so conda's libomp is never loaded;
    # it clashes with torch's bundled libomp on macOS.
    requirements = ["libopenblas=*=*pthreads*", "deepinv", "datasets", "pip::pyiqa"]

    # Minimal version of benchopt required to run this benchmark.
    # Bump it up if the benchmark depends on a new feature of benchopt.
    min_benchopt_version = "1.8"

    sampling_strategy = "run_once"

    def set_data(self, dataset, physics):
        self.dataset = dataset
        self.physics = physics

    def evaluate_result(self, model):
        device = getattr(model, "device", "cpu")
        self.physics = self.physics.to(device)

        # change metrics if needed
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
