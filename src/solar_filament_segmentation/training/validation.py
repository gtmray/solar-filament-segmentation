"""Reproducible validation patches without perturbing training RNG streams."""

import random

import numpy as np
from torch.utils.data import Dataset


class FixedValidationPatches(Dataset):
    """Freeze sampling and augmentation per index for comparable loss curves."""

    def __init__(self, source, count, seed):
        self.source, self.count, self.seed = (
            source,
            min(count, len(source)),
            seed,
        )

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(self.seed + index)
            np.random.seed((self.seed + index) % (2**32))
            return self.source[index]
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
