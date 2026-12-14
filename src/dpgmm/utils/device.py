from typing import Union

import torch
from loguru import logger


def get_device(verbose: bool = False) -> torch.device:
    """
    Detects and returns the available PyTorch hardware device.

    Args:
        verbose (bool, optional): If True, logs the selected device type. Defaults to False.

    Returns:
        torch.device: A device object representing 'cuda' if available, otherwise 'cpu'.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if verbose:
        logger.info(f"Using device: {device.type}")
    return device


def resolve_device(device: Union[torch.device, str]) -> torch.device:
    """
    Returns the device that tensors created on ``device`` will report.

    PyTorch stores tensors on a concrete device: a tensor created on ``"cuda"``
    reports ``cuda:0`` (or the current CUDA device), and
    ``torch.device("cuda") != torch.device("cuda:0")``. Resolving the index
    up front lets device checks compare like with like.

    Args:
        device (torch.device | str): A device, with or without an index.

    Returns:
        torch.device: The same device with an explicit index where the backend
        uses one.
    """
    device = torch.device(device)
    if device.index is not None or device.type == "cpu":
        return device
    if device.type == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.empty(0, device=device).device
