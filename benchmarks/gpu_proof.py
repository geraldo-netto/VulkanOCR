"""Per-process GPU proof: DRM fdinfo counters for this PID only."""

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from benchmark_harness import benchmark_engine
from scoring import load_rgb

from vulkanocr.proof import drm_fdinfo_snapshot


def drm_counters():
    """Nanoseconds of GPU engine time and VRAM this process holds."""
    totals = {}
    for _device, counters in drm_fdinfo_snapshot(include_memory=True).values():
        for key, value in counters.items():
            totals[key] = totals.get(key, 0) + value
    return totals


def main() -> int:
    rgb = load_rgb(sys.argv[1])
    with benchmark_engine("v6-medium") as engine:
        engine.read(rgb)
        print("device:", engine.device_name)
        before = drm_counters()
        start = time.perf_counter()
        for _ in range(5):
            engine.read(rgb)
        wall = (time.perf_counter() - start) / 5
        after = drm_counters()
        for key in sorted(set(before) | set(after)):
            delta = after.get(key, 0) - before.get(key, 0)
            if key.startswith("drm-engine"):
                print(f"  {key:24} +{delta / 1e6 / 5:9.1f} ms of GPU time per read")
            else:
                print(f"  {key:24}  {after.get(key, 0) / 1024:9.1f} MiB held")
        print(f"  wall per read            {wall * 1000:9.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
