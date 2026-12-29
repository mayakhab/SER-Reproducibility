
"""Portable CPU/GPU latency measurement utilities.

New measurements must be reported separately from
historical benchmark results.

The caller supplies the trained model and the exact
preprocessing or input preparation function.
"""

import time
import platform
import numpy as np
import torch


def synchronize(device):

    device = torch.device(device)

    if device.type == "cuda":

        torch.cuda.synchronize(device)


def latency_statistics(values_ms):

    values = np.asarray(
        values_ms, dtype=np.float64
    )

    if values.ndim != 1 or len(values) < 2:

        raise ValueError(
            "At least two measurements are required"
        )

    if not np.isfinite(values).all():

        raise ValueError("Non-finite latency")

    if np.any(values < 0):

        raise ValueError("Negative latency")

    return {
        "Median_ms": float(np.median(values)),
        "P95_ms": float(np.percentile(values, 95)),
        "Mean_ms": float(np.mean(values)),
        "SD_ms": float(np.std(values, ddof=1))
    }


@torch.inference_mode()
def benchmark(
    operation,
    inputs,
    device="cpu",
    warmups=20,
    runs=100
):

    device = torch.device(device)

    if device.type not in {"cpu", "cuda"}:

        raise ValueError("Use CPU or CUDA")

    if device.type == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError("CUDA unavailable")

    if len(inputs) == 0:

        raise ValueError("No benchmark inputs")

    if warmups < 0 or runs < 2:

        raise ValueError("Invalid iteration counts")

    # Warm-up measurements are discarded.

    for i in range(warmups):

        operation(inputs[i % len(inputs)])

    synchronize(device)

    measurements = []

    for i in range(runs):

        item = inputs[i % len(inputs)]

        synchronize(device)

        start = time.perf_counter()

        operation(item)

        synchronize(device)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        measurements.append(elapsed_ms)

    return {
        "measurements_ms": measurements,
        "statistics": latency_statistics(
            measurements
        ),
        "device": str(device),
        "warmups": warmups,
        "runs": runs
    }


def environment_metadata(device="cpu"):

    device = torch.device(device)

    metadata = {
        "device": str(device),
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads":
            torch.get_num_interop_threads()
    }

    if device.type == "cuda":

        metadata["gpu"] = (
            torch.cuda.get_device_name(device)
        )

        metadata["cuda_version"] = (
            torch.version.cuda
        )

    return metadata
