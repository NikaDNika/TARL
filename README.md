# Task-Adaptive Relevancy Learning (TARL) for Language-Conditioned Manipulation

Official implementation of **TARL (Task-Adaptive Relevancy Learning)** for language-conditioned robotic manipulation.

TARL improves frozen vision-language relevancy for downstream manipulation by introducing:

- **Relevancy Refinement**: a lightweight learnable module that adaptively adjusts CLIP-based relevancy maps using RGB-D observations;
- **Paraphrase Consistency Regularization**: an LLM-based language augmentation strategy that encourages consistent action prediction across semantically equivalent instructions.

This repository is built on top of **CLIPort** and **TVRM (Textual--Visual Relevancy and Equivariant Mapping)** style manipulation pipelines.

---

## Overview

Language-conditioned manipulation policies often rely on frozen vision-language priors. While these priors provide useful semantic grounding, they may be misaligned with robot workspaces and are often brittle to instruction paraphrases.

TARL addresses these limitations by:
1. refining frozen CLIP relevancy maps with a learnable task-adaptive module;
2. supervising refinement with patch-level **Binary Cross-Entropy (BCE)** using simulation segmentation masks;
3. improving robustness to synonymous and multilingual instructions via **LLM-generated paraphrases** and **action-space consistency regularization**.

We evaluate TARL on CLIPort-style tabletop manipulation benchmarks and a custom paraphrase test set.

---

## Repository Structure

Key files and folders:

```text
TARL/
├── cliport/                              # CLIPort-based simulation, datasets, tasks, train/eval
│   ├── agents/
│   ├── cfg/
│   ├── environments/
│   ├── models/
│   ├── tasks/
│   ├── dataset.py
│   ├── demos.py                         # data collection
│   ├── eval.py                          # evaluation
│   ├── get_obj_masks.py                 # segmentation/object mask extraction
│   └── train.py                         # CLIPort-side training
│
├── gem/                                 # TVRM/TARL-related models and utilities
│   ├── paraphrases.json                 # training paraphrase candidates
│   ├── paraphrases_test_hard_all_tasks.json
│   ├── build_paraphrase_candidates.py   # paraphrase construction utilities
│   ├── gem_lang_goal.py
│   ├── relevancy_head.py                # TARL relevancy refinement head
│   ├── transporter_lang_goal.py
│   └── ...
│
├── train.py                             # main training entry
├── gem_agent.py                         # TARL / TVRM-style agent wrapper
├── cliport_agent.py                     # CLIPort agent wrapper
├── eval_multi_tasks_all.py              # multi-task evaluation
├── eval_single_task_from_multi.py       # evaluate single task from multi-task model
├── auto_train_single_tasks.py           # helper script for training many single tasks
├── auto_eval_single_tasks_online.py     # helper script for batch evaluation
├── visualize_relevancy_example.py       # visualization of relevancy maps
├── requirements.txt
├── setup.py
└── README.md
```

---

## Installation

### 1. Create conda environment

```bash
conda create -n tarl python=3.8.10
conda activate tarl
```

### 2. Clone repository

```bash
git clone --recursive <YOUR_REPO_URL>.git
cd TARL
```

### 3. Install dependencies

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
export CLIPORT_ROOT=$(pwd)

# Tested environment:
# Ubuntu 20.04, CUDA 11.8, Python 3.8.10

conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
pip install -e .
```

### 4. Optional: install GroundingDINO

If you use additional baseline components depending on GroundingDINO:

```bash
cd GroundingDINO
pip install -e .
cd ..
```

---

## Quick Start

### Environment variables

```bash
export CLIPORT_ROOT=$(pwd)
export PYTHONPATH=$(pwd):$PYTHONPATH
```

---

## Data Collection

Simulation demonstrations can be collected using CLIPort task definitions.

### Example: collect training data

```bash
python cliport/demos.py \
    data_root=/path/to/data \
    n=100 \
    task=put-block-in-bowl-unseen-colors \
    mode=train \
    disp=True
```

### Example: collect validation data

```bash
python cliport/demos.py \
    data_root=/path/to/data \
    n=50 \
    task=put-block-in-bowl-unseen-colors \
    mode=val \
    disp=False
```

### Supported representative tasks

Examples include:

- `align-rope`
- `assembling-kits-seq-unseen-colors`
- `packing-boxes-pairs-unseen-colors`
- `packing-unseen-shapes`
- `packing-unseen-google-objects-group`
- `packing-unseen-google-objects-seq`
- `put-block-in-bowl-unseen-colors`
- `separating-piles-unseen-colors`
- `stack-block-pyramid-seq-unseen-colors`
- `towers-of-hanoi-seq-unseen-colors`

---

## Object Mask Extraction

TARL uses segmentation-based weak supervision during training.

You can extract object masks from the simulation data using:

```bash
python cliport/get_obj_masks.py \
    data_root=/path/to/data \
    task=put-block-in-bowl-unseen-colors
```

These masks are used only during training for the patch-level BCE loss and are **not required at inference time**.

---

## Training

The repository provides a top-level training script:

```bash
python train.py ...
```

Depending on the configuration, this can train CLIPort, TVRM-style baselines, or TARL.

### 1. Train TARL on a single task

```bash
python train.py \
    train.task=put-block-in-bowl-unseen-colors \
    train.agent=gem \
    train.n_demos=100 \
    train.n_steps=20001 \
    train.save_freq_step=100 \
    train.data_root=/path/to/data \
    train.exp_folder=exps \
    dataset.cache=True \
    dataset.dataset_dist=standard \
    wandb.enable=False
```

### 2. Train TARL on the multi-task language-conditioned suite

```bash
python train.py \
    train.task=multi-language-conditioned \
    train.agent=gem \
    train.n_demos=100 \
    train.n_steps=20001 \
    train.save_freq_step=100 \
    train.data_root=/path/to/data \
    train.exp_folder=exps \
    dataset.cache=True \
    dataset.dataset_dist=standard \
    wandb.enable=False
```

### 3. Batch training for single-task experiments

```bash
python auto_train_single_tasks.py
```

This script can be used to launch training over multiple tasks automatically.

---

## Baselines

### Train CLIPort baseline

If you want to run the CLIPort baseline directly through the CLIPort training pipeline:

```bash
python cliport/train.py \
    train.task=put-block-in-bowl-unseen-colors \
    train.agent=cliport \
    train.n_demos=100 \
    train.n_steps=200000 \
    train.save_freq_step=10000 \
    train.exp_folder=exps \
    dataset.cache=False
```

### Train TVRM-style baseline

Use the same top-level `train.py` pipeline with the corresponding model/configuration while disabling TARL-specific modules if needed.

---

## Evaluation

### 1. Evaluate a trained model on a single task

```bash
python cliport/eval.py \
    eval_task=put-block-in-bowl-unseen-colors \
    agent=cliport \
    mode=val \
    n_demos=100 \
    train_demos=100 \
    checkpoint_type=val_missing
```

### 2. Evaluate multi-task model on all tasks

```bash
python eval_multi_tasks_all.py
```

### 3. Evaluate a multi-task model on a specific single task

```bash
python eval_single_task_from_multi.py
```

### 4. Batch evaluation for single-task models

```bash
python auto_eval_single_tasks_online.py
```

---

## Paraphrase Data and Robustness Evaluation

TARL uses offline paraphrase sets generated by an LLM. Relevant files in this repository include:

- `gem/paraphrases.json`
- `gem/paraphrases_test_hard_all_tasks.json`

These files contain instruction rewrites used for training and/or evaluation.

### Types of paraphrases

The paraphrase set may include:
- synonymous English rewrites
- changes in syntax and wording
- Chinese translations
- harder mixed-form language expressions

### Example prompt template

```text
Rewrite the following robotic manipulation instruction into several semantically equivalent variants.

Requirements:
1. Preserve the original task meaning exactly.
2. Provide multiple English paraphrases with different wording.
3. Provide one Chinese translation.
4. Do not change the action order, target object, or target receptacle.

Instruction:
"Put the red block into the blue bowl."
```

### Example outputs

```text
Put the red block in the blue bowl.
Place the red block into the blue bowl.
Move the red block to the blue bowl.
将红色方块放进蓝色碗里。
```

### Build paraphrase candidates

If needed, paraphrase candidates can be processed or rebuilt using:

```bash
python gem/build_paraphrase_candidates.py
```

---

## Relevancy Visualization

To visualize CLIP relevancy and TARL-refined relevancy maps:

```bash
python visualize_relevancy_example.py
```

This is useful for qualitative comparison of:
- frozen CLIP relevancy map
- TARL refined relevancy map
- suppression of background activations
- improved focus on manipulated objects and target receptacles

---

## Main Components

### Relevancy Refinement
Implemented primarily in:

- `gem/relevancy_head.py`

This module learns a multiplicative gating map to refine frozen CLIP relevancy.

### Paraphrase Consistency
Paraphrase construction and loading are handled through:

- `gem/paraphrases.json`
- `gem/paraphrases_test_hard_all_tasks.json`
- `gem/build_paraphrase_candidates.py`

### Agent Wrappers
Main wrappers include:

- `gem_agent.py`
- `cliport_agent.py`

---

## Ablation Settings

The following ablation variants are supported conceptually in this repository:

- **TVRM baseline**: no refinement, no BCE, no consistency
- **Refinement (no BCE)**: refinement only
- **Refinement + BCE**
- **Consistency only**
- **Full TARL**: refinement + BCE + consistency

When reproducing ablations, ensure that the corresponding switches/configurations are correctly enabled or disabled in your training setup.

---

## Example Experiment Workflow

### Step 1: collect demonstrations

```bash
python cliport/demos.py \
    data_root=/path/to/data \
    n=100 \
    task=put-block-in-bowl-unseen-colors \
    mode=train \
    disp=True
```

### Step 2: extract object masks

```bash
python cliport/get_obj_masks.py \
    data_root=/path/to/data \
    task=put-block-in-bowl-unseen-colors
```

### Step 3: train TARL

```bash
python train.py \
    train.task=put-block-in-bowl-unseen-colors \
    train.agent=gem \
    train.data_root=/path/to/data \
    train.n_demos=100 \
    train.n_steps=20001 \
    train.exp_folder=exps \
    wandb.enable=False
```

### Step 4: evaluate

```bash
python eval_single_task_from_multi.py
```

or

```bash
python eval_multi_tasks_all.py
```

depending on whether you evaluate a single-task or multi-task checkpoint.

---

## Notes on Reproducibility

- Unless otherwise stated, experiments use **100 demonstrations per task**.
- Evaluation typically uses **50 held-out test episodes** per task.
- The custom paraphrase benchmark is intentionally harder than the canonical-instruction benchmark.
- On this harder benchmark, **consistency regularization** usually provides the largest gain in task success, while **relevancy refinement** mainly improves spatial grounding quality and complements consistency learning.

---

## Real-World Training

The repository also contains files related to real-world data and training, such as:

- `cliport/train_real.py`
- `cliport/dataset_real.py`
- `gem/real_dataset_processor.py`

If you plan to use real-world data, please adapt the dataset paths and processing pipeline accordingly.

---

## Acknowledgements

This codebase builds upon the open-source implementations of:

- **CLIPort**
- **TVRM / GEM-style language-conditioned manipulation frameworks**
- related simulation and vision-language toolkits

We thank the original authors for releasing their code and resources.

---

## Citation

If you find this repository useful, please consider citing:

```bibtex
@article{tarl2025,
  title={Learning Task-Adaptive Visual-Language Relevancy for Language-Conditioned Manipulation},
  author={Haoyue Luo and Jiening Wu and Baowei Liu},
  journal={...},
  year={2025}
}
```

---
## License

Please refer to the `LICENSE` file in this repository.
```