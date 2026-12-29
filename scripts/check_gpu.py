"""Print what PyTorch sees on the GPU (used to verify the ROCm dev shell)."""

import torch


def main():
    print(f"PyTorch: {torch.__version__}")
    print(f"HIP version: {torch.version.hip}")
    print(f"CUDA available (HIP under the hood): {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible. Check HIP_VISIBLE_DEVICES and the ROCm shell.")

    print(f"Device count: {torch.cuda.device_count()}")
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    print(f"Device 0: {torch.cuda.get_device_name(0)}")
    print(f"gfx target: {getattr(props, 'gcnArchName', 'unknown')}")
    print(f"Memory: {total / 1024**3:.1f} GiB total, {free / 1024**3:.1f} GiB free")

    # Tiny allocation to prove the device actually runs kernels.
    x = torch.ones(1024, device="cuda")
    print(f"Smoke test sum: {x.sum().item():.0f}")


if __name__ == "__main__":
    main()
