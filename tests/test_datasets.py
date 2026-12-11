from src.datasets import LOADERS, load_dataset

import numpy as np
import pytest


@pytest.mark.parametrize("name", list(LOADERS)) # runs once per dataset
def test_loader_contract(name):
    X, y = load_dataset(name)
    assert len(X) == len(y)
    assert set(np.unique(y)) == {-1,+1}  # labels are exactly -/+ 1
    assert not np.isnan(X).any()         # no missing values left
    assert len(np.unique(X, axis=0, return_index=True)[1]) > 0.9 * len(X) 