"""Each way trains the number of values given in the README."""
import pytest
import torch
from lighttuning.networks import SFCN
from lighttuning.ways import WAYS, LowRank, Tuned

# trained values with the head (321 values on the 320 features of the CNN and 640 for its layer norm; 865 and 1,728 for the transformer)
THOUSANDS = dict(cnn_frozen=1, cnn_late_biases=23, cnn_late_scales=12, cnn_early=6, cnn_late=34, cnn_norm_and_bias=39, cnn_plus_last_stage=33217, cnn_full=90298,
               transformer_frozen=3, transformer_norm_and_bias=288, transformer_lora_rank1=58, transformer_lora_rank8=445, transformer_full=150998)


@pytest.mark.parametrize("way", WAYS)
def test_trained_values(way):
    model = Tuned(way)
    assert round(model.trained() / 1000) == THOUSANDS[way]


def test_share_of_the_weights():
    model = Tuned("cnn_norm_and_bias")
    inner = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    assert inner == 38304
    assert round(100 * inner / sum(p.numel() for p in model.parameters()), 2) == 0.04


def test_small_cnn():
    assert round(sum(p.numel() for p in SFCN().parameters()) / 1e6, 1) == 3.0


def test_low_rank_updates_start_at_zero():
    layer = torch.nn.Linear(12, 8)
    x = torch.randn(5, 12)
    updated = LowRank(layer, rank=2).eval()
    assert torch.equal(updated(x), layer(x))
    assert not updated.base.weight.requires_grad and updated.down.requires_grad and updated.up.requires_grad
