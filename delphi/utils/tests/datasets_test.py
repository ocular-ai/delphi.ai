# Author: pstefanou12@
"""Tests that the batch-indexed loaders match a row-by-row DataLoader."""

import pytest
import torch as ch
import torch.utils.data

from delphi.configs import dataset as dataset_configs
from delphi.utils import datasets


def _epochs(loader: torch.utils.data.DataLoader) -> list:
    """Return two epochs of batches, each batch a list of tensors."""
    return [[list(batch) for batch in loader] for _ in range(2)]


def _assert_same(loader, reference, generator, reference_generator) -> None:
    """Assert both loaders give the same batches and leave the same RNG state."""
    ch.manual_seed(1)
    batches = _epochs(loader)
    state = ch.get_rng_state()
    ch.manual_seed(1)
    expected = _epochs(reference)
    assert ch.equal(state, ch.get_rng_state())
    if generator is not None:
        assert ch.equal(generator.get_state(), reference_generator.get_state())
    for epoch, expected_epoch in zip(batches, expected, strict=True):
        for batch, expected_batch in zip(epoch, expected_epoch, strict=True):
            for tensor, expected_tensor in zip(batch, expected_batch, strict=True):
                assert ch.equal(tensor, expected_tensor)


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("batch_size", [7, -1])
def test_regression_loaders_match_a_row_by_row_loader(shuffle, batch_size):
    x, y = ch.randn(53, 3), ch.randn(53, 1)
    config = dataset_configs.DatasetConfig(
        val=0.2, shuffle=shuffle, batch_size=batch_size
    )
    generator = ch.Generator().manual_seed(0)
    reference_generator = ch.Generator().manual_seed(0)
    train, val = datasets.make_train_and_val(config, x, y, generator)
    for loader, size in ((train, batch_size), (val, len(val.dataset))):
        reference = torch.utils.data.DataLoader(
            loader.dataset,
            batch_size=len(loader.dataset) if size == -1 else size,
            shuffle=shuffle,
            generator=reference_generator,
        )
        _assert_same(loader, reference, generator, reference_generator)


@pytest.mark.parametrize("batch_size", [7, -1])
def test_distribution_loaders_match_a_row_by_row_loader(batch_size):
    config = dataset_configs.DatasetConfig(val=0.2, batch_size=batch_size)
    train, val = datasets.make_train_and_val_distr(
        config,
        ch.randn(53, 2),
        datasets.TruncatedExponentialDistributionDataset,
        {"calc_suff_stat": lambda s: ch.cat([s, s.pow(2)], dim=1)},
        ch.Generator().manual_seed(0),
    )
    for loader, size in ((train, batch_size), (val, len(val.dataset))):
        reference = torch.utils.data.DataLoader(
            loader.dataset, batch_size=len(loader.dataset) if size == -1 else size
        )
        # The reference stacks one dummy per row where a batch index gives one.
        ch.manual_seed(1)
        batches = _epochs(loader)
        ch.manual_seed(1)
        expected = _epochs(reference)
        for epoch, expected_epoch in zip(batches, expected, strict=True):
            for batch, expected_batch in zip(epoch, expected_epoch, strict=True):
                assert ch.equal(batch[1], expected_batch[1])
