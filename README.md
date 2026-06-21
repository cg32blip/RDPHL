# Residual-Gated Differentiable Plasticity as an Alternative to Meta-Learning in Target-Driven Visual Navigation

## Setup

- Clone the repository with `git clone https://github.com/cg32blip/RDPHL`.

- Install the necessary packages. If you are using conda then simply run 'conda create --name <env> --file requirements.txt`.

- Download the [data](https://prior-datasets.s3.us-east-2.amazonaws.com/savn/data.tar.gz) to the `eotp` directory. Untar with
```bash
tar -xzf pretrained_models.tar.gz
tar -xzf data.tar.gz
```

The `data` folder contains:

- `thor_offline_data` which is organized into sub-folders, each of which corresponds to a scene in [AI2-THOR](https://ai2thor.allenai.org/). For each room we have  the [ResNet 18](https://arxiv.org/abs/1512.03385) features of all possible locations in addition to a metadata and [NetworkX](https://networkx.github.io/) graph of possible navigations in the scene.
- `thor_glove` which contains the [GloVe](https://nlp.stanford.edu/projects/glove/) embeddings for the navigation targets.

Note that the starting positions and scenes for the test and validation set may be found in `test_val_split`.

## How to Train your models

You may train your own models by using the commands below.

#### Training
```bash
python main.py \
    --title hebbian_train \
    --model EOTP \
    --workers 8
```

## How to Evaluate your Trained Model

You may use the following commands for evaluating models you have trained.

#### Evaluate
```bash
python full_eval.py \
    --title EOTP \
    --model EOTP \
    --results_json eotp_results.json \

cat eotp_results.json
```