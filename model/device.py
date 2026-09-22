"""Host-to-device transfers that do not wait for queued GPU work.

torch.tensor(values, device="cuda") performs a blocking copy, which drains the
stream on every call. Staging through pinned memory lets the copy queue behind
earlier kernels, so the CPU can keep launching work.
"""
import torch


def to_device(values, device, dtype=torch.long):
    tensor = torch.tensor(values, dtype=dtype)
    if device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


def token_chunks(rows, device):
    """Pack ragged token rows into one transfer and return per-row [1, T] views."""
    flat = to_device([token for row in rows for token in row], device)[None]
    return list(flat.split([len(row) for row in rows], dim=1))
