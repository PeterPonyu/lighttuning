import nibabel as nib
import numpy as np
import pytest
import torch
from lighttuning.inputs import SMALL_CNN_BOX, UnusableScan, crop, head_centre, head_mask, load_scan, prepare, vary
from lighttuning.made_up import head


def save(path, volume, spacing=(1.0, 1.0, 1.0)):
    nib.save(nib.Nifti1Image(volume.astype(np.float32), np.diag([*spacing, 1.0])), path)
    return path


def test_crop_from_the_top_of_the_head(tmp_path):
    path = save(tmp_path / "a.nii.gz", head())
    volume = load_scan(path)
    mask = head_mask(volume)
    top = np.flatnonzero(mask.any(axis=(0, 1)))[-1]
    assert head_centre(mask)[2] == top - 82
    x = prepare(path)
    assert x.shape == (160, 160, 160) and x.dtype == np.float16
    assert abs(float(x.astype(float).mean())) < 1e-2 and abs(float(x.astype(float).std()) - 1) < 1e-2
    assert prepare(path, SMALL_CNN_BOX).shape == SMALL_CNN_BOX


def test_other_voxels_give_nearly_the_same_crop(tmp_path):
    fine = prepare(save(tmp_path / "a.nii.gz", head(shape=(180, 220, 230))))
    coarse = prepare(save(tmp_path / "b.nii.gz", head(shape=(150, 183, 192), spacing=(1.2, 1.2, 1.2)), (1.2, 1.2, 1.2)))
    assert np.corrcoef(fine.ravel().astype(float), coarse.ravel().astype(float))[0, 1] > 0.8


def test_a_slab_is_refused(tmp_path):
    with pytest.raises(UnusableScan):
        prepare(save(tmp_path / "slab.nii.gz", head(shape=(180, 220, 100))))


def test_zeros_outside_the_volume():
    x = crop(np.ones((20, 20, 20)), np.array([10, 10, 10]), (40, 40, 40)).astype(float)
    assert np.isclose((x > 0).sum(), 20**3)


def test_changes_are_small_and_differ_between_scans():
    torch.manual_seed(1)
    x = torch.randn(6, 1, 16, 16, 16)
    y = vary(x)
    assert y.shape == x.shape and not torch.equal(x, y)
    for before, after in zip(x, y):  # flips and moves keep all voxels: sorted values differ by one factor and one offset
        a, b = before.flatten().sort().values, after.flatten().sort().values
        slope = (b[-1] - b[0]) / (a[-1] - a[0])
        assert 0.92 <= slope <= 1.08 and torch.allclose(b, a * slope + (b[0] - a[0] * slope), atol=1e-4)
