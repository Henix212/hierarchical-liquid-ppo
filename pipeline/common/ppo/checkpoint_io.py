"""SB3 checkpoint I/O compatible with PyTorch 2.12+ nested zip loads."""

from __future__ import annotations

import io
import os
import pathlib
import warnings
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import json_to_data, open_path
from stable_baselines3.common.type_aliases import TensorDict
from stable_baselines3.common.utils import get_device


def load_from_zip_file_compat(
    load_path: str | pathlib.Path | io.BufferedIOBase,
    load_data: bool = True,
    custom_objects: dict[str, Any] | None = None,
    device: th.device | str = "auto",
    verbose: int = 0,
    print_system_info: bool = False,
) -> tuple[dict[str, Any] | None, TensorDict, TensorDict | None]:
    file = open_path(load_path, "r", verbose=verbose, suffix="zip")
    device = get_device(device=device)
    try:
        with zipfile.ZipFile(file) as archive:
            namelist = archive.namelist()
            data = None
            pytorch_variables = None
            params: TensorDict = {}

            if print_system_info:
                if "system_info.txt" in namelist:
                    print(archive.read("system_info.txt").decode())
                else:
                    warnings.warn("No system_info.txt in checkpoint.", UserWarning)

            if "data" in namelist and load_data:
                data = json_to_data(archive.read("data").decode(), custom_objects=custom_objects)

            for file_path in [n for n in namelist if os.path.splitext(n)[1] == ".pth"]:
                file_content = io.BytesIO(archive.read(file_path))
                th_object = th.load(file_content, map_location=device, weights_only=True)
                if file_path in {"pytorch_variables.pth", "tensors.pth"}:
                    pytorch_variables = th_object
                else:
                    params[os.path.splitext(file_path)[0]] = th_object
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Error: the file {load_path} wasn't a zip-file") from exc
    finally:
        if isinstance(load_path, (str, pathlib.Path)):
            file.close()
    return data, params, pytorch_variables


@contextmanager
def sb3_zip_load_compat() -> Iterator[None]:
    import stable_baselines3.common.base_class as base_class
    import stable_baselines3.common.save_util as save_util

    original_save_util = save_util.load_from_zip_file
    original_base_class = base_class.load_from_zip_file
    save_util.load_from_zip_file = load_from_zip_file_compat
    base_class.load_from_zip_file = load_from_zip_file_compat
    try:
        yield
    finally:
        save_util.load_from_zip_file = original_save_util
        base_class.load_from_zip_file = original_base_class


def load_ppo(path: str | Path, env=None) -> PPO:
    with sb3_zip_load_compat():
        return PPO.load(str(path), env=env)
