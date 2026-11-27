from __future__ import annotations

import platform
import sys


def main() -> int:
    try:
        import torch
        import ultralytics
    except ImportError as exc:
        raise SystemExit(f"missing package: {exc}. Install requirements first.") from exc

    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")
    print(f"torch: {torch.__version__}")
    print(f"ultralytics: {ultralytics.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU is not available in this Python environment.")
        return 2
    print(f"cuda_runtime: {torch.version.cuda}")
    print(f"gpu_count: {torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(
            f"gpu[{index}]: {props.name}, "
            f"vram={props.total_memory / (1024 ** 3):.1f} GiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
