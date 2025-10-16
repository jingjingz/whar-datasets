from typing import Callable, List
import numpy as np
from whar_datasets.core.config import WHARConfig, TransformType
from whar_datasets.core.features.wavelet_transform import signal_to_dwt_grid


def get_transform(cfg: WHARConfig) -> Callable[[np.ndarray], List[np.ndarray]]:
    transform: Callable[[np.ndarray], List[np.ndarray]]
    if cfg.transform == TransformType.DWT:

        def transform_dwt(x: np.ndarray):
            grid, lengths = signal_to_dwt_grid(x)
            return [grid, np.array(lengths)]

        transform = transform_dwt
    elif cfg.transform == TransformType.STFT:
        transform = lambda x: []  # noqa: E731
    else:
        transform = lambda x: []  # noqa: E731
    return transform
