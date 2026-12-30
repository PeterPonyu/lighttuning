# lighttuning

How much of a pretrained 3D network should be trained for brain scans from a hospital that gave no training data?

The package holds 13 ways to adapt two public networks for T1-weighted brain MRI, from a new head on frozen features to full fine-tuning, a small network trained from scratch, the program that trains and scores them with every site held out in turn, and four corrections for sites of other studies. It works for age and for sex. It contains no scans and no weights.

## Install

```
pip install .
pip install pytest && pytest tests     # a few minutes on a processor
```

Python 3.10 or later. Training the full networks needs a GPU with 40 GB of memory. Download the `.pth` file of [ResEnc-L, SimCLR](https://huggingface.co/MIC-DKFZ/ResEncL-OpenMind-SimCLR) and of [Primus-M, MAE](https://huggingface.co/MIC-DKFZ/PrimusM-OpenMind-MAE); their terms are on these pages.

## Try it without scans

The first command writes made-up heads. The cubes are small and training is short, so the errors mean nothing.

```
python -m lighttuning example scans --people 24
python -m lighttuning prepare scans/scans.csv study --size 64
python -m lighttuning train study cnn_frozen --size 64 --fewest 4 --epochs 2
python -m lighttuning train study cnn_norm_and_bias --size 64 --fewest 4 --epochs 2 --rate 3e-4
python -m lighttuning score study
```

## Use it on your scans

Write a table with the columns `scan` (a name), `site`, `age` in years and `path` (NIfTI file); for sex also `girl` (0 or 1).

```
python -m lighttuning prepare scans.csv study
python -m lighttuning search study cnn_norm_and_bias --weights resencl_simclr.pth
python -m lighttuning train study cnn_norm_and_bias --weights resencl_simclr.pth --seed 0
python -m lighttuning train study sfcn --epochs 320 --seed 0
python -m lighttuning score study
```

`train` holds out every site in turn; 15% of the remaining scans choose the epoch. `search` tries four learning rates and never uses the held-out site. It is written for four sites (CBIC, CUNY, RU and SI of the Healthy Brain Network). For others, change the tables at the top of `search.py` or pass `--rate`. `score` averages errors within sites, then over sites and seeds, with 95% intervals.

## The ways of tuning

Every way also trains the head, a layer normalisation and a linear layer.

| Way | Trained in the pretrained network | Values (thousands, with head) |
|---|---|---|
| `cnn_frozen` | nothing | 1 |
| `cnn_late_biases` | biases of the last three stages | 23 |
| `cnn_late_scales` | normalisation scales of the last three stages | 12 |
| `cnn_early` | scales and biases of the stem and the first three stages | 6 |
| `cnn_late` | scales and biases of the last three stages | 34 |
| `cnn_norm_and_bias` | scales and biases of all stages | 39 |
| `cnn_plus_last_stage` | the same, and all weights of the last stage | 33,217 |
| `cnn_full` | everything | 90,298 |
| `transformer_frozen` | nothing | 3 |
| `transformer_norm_and_bias` | scales and biases of all blocks | 288 |
| `transformer_lora_rank1` | updates of rank 1 in the attention of the last eight blocks | 58 |
| `transformer_lora_rank8` | updates of rank 8 in the attention of the last eight blocks | 445 |
| `transformer_full` | everything | 150,998 |

`sfcn` is the small network that is trained from scratch. A pretrained network trained without `--weights` starts from random values.

## At a site of another study

| Function | What it does |
|---|---|
| `score.after_ten_scans` | error as trained and after one offset per site, the mean residual on ten labelled scans; mean of 20 draws |
| `correct.pays` | tells from the labelled scans alone whether to use the offset: only if it exceeds twice its standard error |
| `correct.expected_error` | the error to expect at a site, as trained and with an offset from *k* labelled scans, from the shift of the site and the spread of its errors |
| `correct.tune_on` | trains a model further on the ten labelled scans |
| `correct.landmarks`, `standard`, `match` | matches the histogram of a scan, or of its site, to the training study |
| `correct.without_labels` | moves the features of a site to those of the training sites by scales and biases alone |

```python
import numpy as np
from lighttuning import correct, score

error = score.after_ten_scans(age, prediction, site)            # {site: (as trained, after the offset)}
mean, low, high = score.t_interval([after for _, after in error.values()])
```

## What tuning changes

`inside.change(start, tuned)` compares a tuned encoder with the pretrained one, part by part: how far the scales, biases and weights of every stage of the CNN, or the blocks of the transformer, have moved relative to their size. In the study, light tuning changed the scales of the CNN by half to twice their size, and full fine-tuning left them almost as they were and rewrote the weights.

## Licence and citation

The code is under the MIT licence. The networks were rebuilt from the names and shapes of the tensors in the released files, the transformer with the blocks of [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0), which is installed as a dependency. The numbers behind the results are at https://doi.org/10.6084/m9.figshare.35508175. Please cite the entry in `CITATION.cff`.
