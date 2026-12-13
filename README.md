# 📣 AMwithLLMs 📣

This repository contains the details of the project: **Argument Mining with Fine-Tuned Large Language Models**. *Fine-tuning* involves further training of a pre-trained model on a downstream dataset. This helps general-purpose LLL pre-training to be complemented with task specific supervised training.

<br>

# 📂 Repository Structure

This repository is organized as follows:

1) **abstRCT:** this directory contains the materiel for experiments on the Abstracts of Randomized Controlled Trials (AbstRCT) dataset.
1) **cdcp:** this directory contains the materiel for experiments on the Cornell eRulemaking Corpus (CDCP) dataset.
2) **mega:** this directory contains the materiel for implementation of a combined dataset consisting of all three datasets.
3) **pe:** this directory contains the materiel for experiments on the Persuasive Essays (PE) dataset.

```
.
├── abstRCT
│   ├── data               # raw AbstRCT CSVs (neo, gla, mix)
│   ├── datasets           # generated instruction-tuning files
│   ├── scripts            # data preparation, fine-tuning, evaluation
│   ├── utils              # post-processing helpers
│   └── run_experiments.sh
├── cdcp
│   ├── datasets
│   ├── scripts
│   ├── utils
│   └── run_experiments.sh
├── mega
│   ├── datasets
│   └── scripts
└── pe
    ├── data               # raw PE essays and train/test split
    ├── datasets
    ├── scripts
    ├── utils
    └── run_experiments.sh
```

Each dataset folder also holds the fine-tuned LoRA adapters, predictions and classification reports of our runs (`finetuned_models*`), the LLaMA-Factory training configurations (`ft_arg_files`) and, for AbstRCT and CDCP, training logs (`experiment_logs`).

<br>

# ⛓️ Models

We experiment with the following models:

- **LLaMA-3-8B-Instruct** -- [**Meta AI**](meta-llama/Meta-Llama-3-8B-Instruct)
- **LLaMA-3-70B-Instruct** -- [**Meta AI**](meta-llama/Meta-Llama-3-70B-Instruct)
- **LLaMA-3.1-8B-Instruct** -- [**Meta AI**](meta-llama/Meta-Llama-3.1-8B-Instruct)

- **Gemma-2-9B-it** -- [**Google**](google/gemma-2-9b-it)
- **Qwen-2-7B-Instruct** -- [**Qwen**](Qwen/Qwen2-7B-Instruct)
- **Mistral-7B-Instruct** -- [**Mistral AI**](mistralai/Mistral-7B-Instruct-v0.3)
- **Phi-3-mini-instruct** -- [**Microsoft**](microsoft/Phi-3-mini-4k-instruct)

<br>

# 🎛️ Tasks

We experiment on the three tasks of an Argument Mining (AM) pipeline:

1) **Argument Component Classification (ACC):** ACC involves classifying an argument component as either *Major Claim*, *Claim* or *Premise*.
2) **Argument Relation Identification (ARI):** ARI involves classifying pairs of argument components as either *Related* or *Non-related*.
3) **Argument Relation Classification (ARC):** ARC involves classifying an argument relation as either *Support* or *Attack*.

<br>

# 📦 Requirements

We use the following versions of the packages:

```
torch==2.4.0
gradio==4.43.0
pydantic==2.9.0
LLaMA-Factory==0.9.0
transformers==4.44.2
bitsandbytes==0.43.1
pandas
datasets
scikit-learn
tqdm
```

<br>

# 🚀 Getting Started

### 1. Set up the environment

```bash
git clone https://github.com/mohammadoumar/am_llms.git
cd am_llms

# LLaMA-Factory must sit in the project root: the fine-tuning scripts look for ./LLaMA-Factory
git clone https://github.com/hiyouga/LLaMA-Factory.git
pip install -e "./LLaMA-Factory[torch,bitsandbytes]"

pip install pandas datasets scikit-learn tqdm
```

Pin the package versions listed under [Requirements](#-requirements) if you run into compatibility issues. A CUDA GPU is required for fine-tuning and inference.

### 2. Prepare the datasets

The generated files are already included in each `datasets/` folder; run these commands to rebuild them. AbstRCT and PE are read from the CSVs in this repository, CDCP is downloaded from the Hugging Face Hub ([DFKI-SLT/cdcp](https://huggingface.co/datasets/DFKI-SLT/cdcp)).

```bash
# AbstRCT: acc, aric or joint
python abstRCT/scripts/prepare_data.py --task acc

# CDCP: acc, ari, arc or joint
python cdcp/scripts/prepare_data.py --task acc

# PE: essay-level ACC, without or with paragraph tags
python pe/scripts/prepare_data.py
python pe/scripts/prepare_data.py --tags

# Combined ACC dataset (AbstRCT + CDCP + PE)
python mega/scripts/prepare_data.py
```

Every script accepts `--help` for its options (input and output folders, cache folder, …).

### 3. Fine-tune and run inference

Each fine-tuning script registers the training file with LLaMA-Factory, trains a LoRA adapter (QLoRA, 4-bit, 5 epochs), runs inference on the test set(s) and saves the predictions. The CDCP and PE scripts also print and save a classification report; for AbstRCT and the combined model, score the predictions with the evaluation scripts in step 4.

```bash
# AbstRCT: <model> <task: acc | aric | joint>
python abstRCT/scripts/abstRCT_finetune.py unsloth/llama-3-8b-Instruct-bnb-4bit acc

# CDCP: <model> <task: acc | ari | arc | joint>
python cdcp/scripts/CDCP_finetune.py unsloth/llama-3-8b-Instruct-bnb-4bit ari

# PE: <model> <chat template> <task: acc | ari | arc> <tags: 0 | 1> <context: essay | paragraph>
python pe/scripts/PE_finetune.py unsloth/Qwen2-7B-Instruct-bnb-4bit qwen acc 1 essay

# Combined ACC model
python mega/scripts/mega_acc_finetune.py unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit mega
```

The AbstRCT, CDCP and mega scripts use the `llama3` chat template; change `template` in the script when fine-tuning another model family (`gemma`, `qwen`, `phi`, `mistral`).

To run a batch of models and tasks, edit the model and task lists in `run_experiments.sh` and run it from the dataset folder:

```bash
cd abstRCT && bash run_experiments.sh
```

For PE, `pe/scripts/run_all.sh` runs every task for Gemma, Qwen, Phi and Mistral (run it from `pe/scripts`).

Adapters, predictions and reports are written to `finetuned_models_run3/` (AbstRCT, CDCP) or `finetuned_models/` (PE, mega) inside the dataset folder.

### 4. Evaluate

The evaluation scripts score saved predictions without re-running inference. They print a classification report and save it next to the predictions.

```bash
# AbstRCT: all three test sets (neo, gla, mix)
python abstRCT/scripts/evaluate.py --task aric --model unsloth/llama-3-8b-Instruct-bnb-4bit

# CDCP
python cdcp/scripts/evaluate.py --task acc --model unsloth/llama-3-8b-Instruct-bnb-4bit

# PE
python pe/scripts/evaluate.py --task acc --context essay --tags --model unsloth/Qwen2-7B-Instruct-bnb-4bit

# Combined model, on each dataset's test set
python mega/scripts/evaluate.py --model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit
```

Use `--run-dir` (AbstRCT, CDCP) to score an earlier run such as `finetuned_models_run1`, and `--epochs` to pick a results file trained for a different number of epochs.

### 5. Explore the data

```bash
# Relation-type distribution and relation counts for an AbstRCT split
python abstRCT/scripts/data_statistics.py --split neo/test.csv
```

<br>

# 💻 Platform and Compute

- For fine-tuning LLMs, we use [**LLaMA-Factory.**](https://github.com/hiyouga/LLaMA-Factory)
- For model checkpoints, we use [**Unsloth.**](https://unsloth.ai/)
- We also use [**Hugging Face.**](https://huggingface.co/)

All experiments have been performed on the High Performance Cluster at [**La Rochelle Université.**](https://www.univ-larochelle.fr/)
