
from copy import deepcopy
from typing import Any


def build_from_cfg(cfg: Any):
    if cfg is None:
        return None
    if isinstance(cfg, (list, tuple)):
        return [build_from_cfg(item) for item in cfg]
    if not isinstance(cfg, dict):
        return cfg

    cfg = deepcopy(cfg)
    if 'type' not in cfg:
        return cfg

    obj_type = cfg.pop('type')
    if isinstance(obj_type, str):
        raise TypeError(
            f'Pure LA-DBNet config does not support string type={obj_type!r}. '
            'Import the class and use type=ClassName instead.'
        )
    if not callable(obj_type):
        raise TypeError(f'type must be a class/callable, got {type(obj_type)}')
    return obj_type(**cfg)
