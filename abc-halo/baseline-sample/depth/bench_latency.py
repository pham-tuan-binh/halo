#!/usr/bin/env python
"""Latency and memory of the depth estimator at 640x480, per device, threads and batch.

Self-contained (torch, torchvision, transformers; no abc_rl), so it runs on any host:

    python baseline-sample/depth/bench_latency.py --device cpu --threads 1,4,8 --batch 1,4
    python baseline-sample/depth/bench_latency.py --device cuda --batch 1,4,16

Prints one ``bench`` line per setting: median seconds per batch and per frame over
``--repeats`` timed calls after two warm-up calls, process RSS after loading and its
peak, and CUDA memory when on a GPU. Input frames are random 480x640 images (the cost
does not depend on content).
"""

from __future__ import annotations

import argparse
import resource
import time

import numpy as np

_REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
_REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"


def _rss_mb() -> float:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * 4096 / 1e6


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", default="", help="comma list; CPU only")
    ap.add_argument("--batch", default="1")
    ap.add_argument("--repeats", type=int, default=8)
    args = ap.parse_args()
    rss_start = _rss_mb()
    import torch  # noqa: PLC0415  # imported here so the RSS before it is measurable
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: PLC0415

    rss_torch = _rss_mb()
    t0 = time.perf_counter()
    proc = AutoImageProcessor.from_pretrained(_REPO, revision=_REVISION, backend="torchvision")
    model = AutoModelForDepthEstimation.from_pretrained(_REPO, revision=_REVISION).eval()
    model.to(args.device)
    load_s = time.perf_counter() - t0
    rss_model = _rss_mb()
    print(
        f"bench_load device={args.device} load_s={load_s:.2f} rss_python_mb={rss_start:.0f} "
        f"rss_torch_mb={rss_torch:.0f} rss_model_mb={rss_model:.0f}"
    )
    rng = np.random.default_rng(0)
    threads = [int(t) for t in args.threads.split(",") if t] or [torch.get_num_threads()]
    for n_threads in threads:
        torch.set_num_threads(n_threads)
        for batch in (int(b) for b in args.batch.split(",")):
            images = [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(batch)]
            times = []
            for i in range(args.repeats + 2):
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t = time.perf_counter()
                inputs = proc(images=images, return_tensors="pt").to(args.device)
                with torch.inference_mode():
                    pred = model(**inputs).predicted_depth
                    pred = torch.nn.functional.interpolate(
                        pred[:, None], size=(480, 640), mode="bilinear", align_corners=False
                    )
                pred.cpu()
                if i >= 2:
                    times.append(time.perf_counter() - t)
            gpu = ""
            if args.device.startswith("cuda"):
                gpu = f" cuda_peak_mb={torch.cuda.max_memory_allocated() / 1e6:.0f}"
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
            med = float(np.median(times))
            print(
                f"bench device={args.device} threads={n_threads} batch={batch} "
                f"s_per_batch={med:.3f} s_per_frame={med / batch:.3f} "
                f"peak_rss_mb={peak:.0f}{gpu}",
                flush=True,
            )


if __name__ == "__main__":
    main()
