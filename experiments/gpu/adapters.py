"""Select physical compute adapters without silently substituting a different GPU."""

import re

BACKENDS = ("Vulkan", "D3D12", "Metal")


def normalized(text):
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def select(adapters, device="", backend=""):
    """Prefer discrete hardware, then Vulkan. Explicit filters are mandatory."""
    target = normalized(device)
    if device and not target:
        raise ValueError("Enter a GPU name containing letters or numbers.")
    candidates = []
    for adapter in adapters:
        info = adapter.info
        kind = info["adapter_type"]
        api = info["backend_type"]
        if kind not in ("DiscreteGPU", "IntegratedGPU") or api not in BACKENDS:
            continue
        if target not in normalized(info["device"]):
            continue
        if backend and backend.casefold() != api.casefold():
            continue
        candidates.append(adapter)
    if not candidates:
        raise RuntimeError(
            f"No physical GPU matched device={device!r}, backend={backend!r}. "
            "Check --list-adapters and the graphics driver. No CPU fallback was used."
        )
    return min(
        candidates,
        key=lambda a: (
            a.info["adapter_type"] != "DiscreteGPU",
            BACKENDS.index(a.info["backend_type"]),
        ),
    )
