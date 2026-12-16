"""The graphics card: a memory limit, freeing memory, and warnings when other programs use it."""
import time

import numpy as np


def free_gpu():
    """Give the memory of deleted models back, to the next model and to other programs."""
    import gc
    import torch
    gc.collect()                       # models point to themselves, so without this their memory stays taken
    torch.cuda.empty_cache()


def cap_memory(max_gb):
    """Limit this program to max_gb of the card's memory; 0 means no limit."""
    # past the limit a job stops with an error instead of spilling into normal memory, which on Windows crawls
    import torch
    if not max_gb or not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    torch.cuda.set_per_process_memory_fraction(min(1.0, max_gb / total))


def add_arguments(p, max_gb=7.0):
    """The --max-gpu-gb option, 7 of the laptop's 8 GB by default."""
    p.add_argument("--max-gpu-gb", type=float, default=max_gb,
                   help=f"GPU memory limit in GB (default {max_gb}; 0 = no limit)")


GPU_NEED_GB = 6.0         # free memory VGGT and Hunyuan3D-2mv need (they peak at 5.7 and 6 GB)
CLOSE_GPU_APPS = "close other programs that use the GPU (games, 3D or video apps, Bambu Studio)"


def gpu_memory_warning(need_gb=GPU_NEED_GB):
    """A warning if other programs leave too little of the card's memory free, else None."""
    import torch
    if not torch.cuda.is_available():
        return None
    free, total = (x / 2 ** 30 for x in torch.cuda.mem_get_info())
    if free >= need_gb:
        return None
    return (f"warning: only {free:.1f} of {total:.1f} GB of GPU memory is free, the models need about "
            f"{need_gb:.1f} GB; they may run several times slower - {CLOSE_GPU_APPS}")


GPU_BUSY = 25                # how busy, in percent, other programs may keep the card before the run warns


def gpu_busy_warning(samples=4, every=0.25, limit=GPU_BUSY):
    """A warning if other programs keep the card busy, else None."""
    # seen on the lighter video: 39 % busy before the run made Hunyuan3D-2mv take over 3 minutes instead of 2
    import subprocess
    use = []
    for k in range(samples):
        try:
            # nvidia-smi asked 4 times, and the median used
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.split()
            use.append(float(out[0]))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None                          # no NVIDIA tools: nothing to say
        if k < samples - 1:
            time.sleep(every)
    busy = float(np.median(use))
    if busy < limit:
        return None
    return (f"warning: another program keeps the GPU {busy:.0f} % busy; the models run slower (minutes) - "
            "close games, videos and 3D apps before a run")
