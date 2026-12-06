import deepinv as dinv
import torch
from benchopt import BaseObjective
from torch.utils.data import DataLoader


class Objective(BaseObjective):
    name = "DIV2K Poisson Deblurring"
    url = (
        "https://github.com/deepinv/benchmarks/tree/main/deepinv_bench/benchmarks/"
        "div2k_poisson_deblurring"
    )
    requirements = ["deepinv", "datasets"]
    min_benchopt_version = "1.8"
    sampling_strategy = "run_once"

    def set_data(self, dataset, physics):
        self.dataset = dataset
        self.physics = physics

    def evaluate_result(self, model):
        device = getattr(model, "device", None) or "cpu"
        # Score the same interior and use a fixed intensity range. Clipping
        # applies only to the scored images, never to the measurements.
        metric_kwargs = dict(center_crop=-16, norm_inputs="clip")
        metrics = [
            dinv.loss.PSNR(min_pixel=0, max_pixel=1, **metric_kwargs),
            dinv.loss.SSIM(min_pixel=0, max_pixel=1, **metric_kwargs),
            dinv.loss.LPIPS(net_type="alex", device=device, **metric_kwargs),
        ]

        return dinv.test(
            model,
            DataLoader(self.dataset),
            self.physics.to(device),
            online_measurements=False,
            device=device,
            metrics=metrics,
            compare_no_learning=False,
        )

    def get_one_result(self):
        class AdjointBaseline(torch.nn.Module):
            def forward(self, y, physics, **kwargs):
                return physics.A_adjoint(y)

        return {"model": AdjointBaseline()}

    def get_objective(self):
        return {"train_dataset": self.dataset, "physics": self.physics}
