"""HOSTCENSUS — host-memory census probe for leak localization (read-only).

Fires on node-leader ranks (LOCAL_RANK==0, i.e. rank0 on s70 and rank16 on
s71) every 5 global steps. Discriminator logic:
  - gc-visible tensors/storages/numpy grow with RSS  -> Python reference leak
  - gc-visible flat while RSS grows                  -> C++-side retention
    (mooncake transfer buffers / HCCL host staging / pinned H2D / glibc arenas)
Never raises: all failures are swallowed; training is never at risk.
"""

import gc
import os
from contextlib import suppress
from pathlib import Path

_SMAPS_ROLLUP_MIN_FIELDS = 3


def host_census_probe(_trainer, step):  # noqa: C901
    try:
        try:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        except ValueError:
            local_rank = 0
        if local_rank != 0:
            return
        if step % 5 != 1:
            return

        import torch

        try:
            import numpy as np
        except ImportError:
            np = None

        rollup = {}
        try:
            with Path("/proc/self/smaps_rollup").open() as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= _SMAPS_ROLLUP_MIN_FIELDS:
                        rollup[parts[0].rstrip(":")] = parts[1]
        except OSError:
            pass

        n_tensor = 0
        tensor_mb = 0.0
        n_storage = 0
        storage_mb = 0.0
        n_numpy = 0
        numpy_mb = 0.0
        type_counts = {}
        for obj in gc.get_objects():
            try:
                cls = type(obj)
                name = cls.__name__
                type_counts[name] = type_counts.get(name, 0) + 1
                if cls is torch.Tensor:
                    if obj.device.type == "cpu":
                        n_tensor += 1
                        tensor_mb += obj.numel() * obj.element_size()
                elif cls is torch.UntypedStorage:
                    n_storage += 1
                    storage_mb += obj.nbytes()
                elif np is not None and isinstance(obj, np.ndarray):
                    n_numpy += 1
                    numpy_mb += obj.nbytes
            except Exception:  # noqa: BLE001, S110
                pass

        top_types = sorted(type_counts.items(), key=lambda kv: -kv[1])[:12]
        print(  # noqa: T201
            "[HOSTCENSUS] step={step} rss_kb={rss} anon_kb={anon} "
            "privdirty_kb={pd} tensors={nt} tensor_mb={tm:.1f} "
            "storages={ns} storage_mb={sm:.1f} numpy={nn} numpy_mb={nm:.1f} "
            "top_types={tt}".format(
                step=step,
                rss=rollup.get("Rss", "-1"),
                anon=rollup.get("Anonymous", "-1"),
                pd=rollup.get("Private_Dirty", "-1"),
                nt=n_tensor,
                tm=tensor_mb / 1e6,
                ns=n_storage,
                sm=storage_mb / 1e6,
                nn=n_numpy,
                nm=numpy_mb / 1e6,
                tt=top_types,
            ),
            flush=True,
        )
    except Exception as e:  # noqa: BLE001
        with suppress(Exception):
            print(f"[HOSTCENSUS] probe error: {e}", flush=True)  # noqa: T201
