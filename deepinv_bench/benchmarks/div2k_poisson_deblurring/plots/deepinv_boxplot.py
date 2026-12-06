from deepinv_bench.benchmarks.plots.deepinv_boxplot import Plot as _Plot


class Plot(_Plot):
    name = "Deepinv Boxplot"
    options = {"metric": ["PSNR", "SSIM", "LPIPS"]}
