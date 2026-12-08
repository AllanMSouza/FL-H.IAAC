# FedLTA

FedLTA is a project based on Flower that implements the traditional architecture `client|server` of Federated Learning (FL).
It has support for TensorFlow and PyTorch. 

## Current implemented strategies

| Strategy | PyTorch | TensorFlow |
| :---         |     :---:      |          ---: |
| [FedAvg](http://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf) | :heavy_check_mark:  | :heavy_check_mark:  |
| [FedPer](https://arxiv.org/pdf/1912.00818.pdf) | :heavy_check_mark: | :heavy_check_mark: |
| [FedProto](https://ojs.aaai.org/index.php/AAAI/article/view/20819) | :heavy_check_mark: | :heavy_check_mark: |
| [FedClassAvg](https://dl.acm.org/doi/pdf/10.1145/3545008.3545073) | :heavy_check_mark: | :white_check_mark: |
| [FedAvgM](https://arxiv.org/pdf/1909.06335.pdf) | :heavy_check_mark: | :white_check_mark: |
| [FedYogi](https://arxiv.org/pdf/2003.00295.pdf) | :heavy_check_mark: | :white_check_mark: |
| [QFedAvg](https://arxiv.org/pdf/1905.10497.pdf) | :heavy_check_mark: | :white_check_mark: |
| FedPredict | :heavy_check_mark: | :white_check_mark: |

## Available datasets

Datasets currently handled by the data loaders include CIFAR-10, MNIST, EMNIST, GTSRB, Motion sense, and UCI-HAR. Non-IID partition generation is available for the datasets supported by `generate_non_iid_dataset.py`; see [DATASETS.md](DATASETS.md) for preparation details.

## Basic experiments: FedAvg and FedPredict

The examples below use PyTorch, CIFAR-10, and 20 clients with a non-IID partition. Run the commands from the repository root and in the same Python environment where you installed the dependencies.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

The simulation uses Flower/Ray and can run clients in parallel. The examples below use a small number of rounds for an initial run.

### 2. Generate the dataset and client partitions

The command downloads CIFAR-10 if needed and creates local partitions for the 20 clients. `alpha=0.1` produces a more heterogeneous non-IID distribution; `class_per_client=2` limits each client to two classes.

```bash
python3 generate_non_iid_dataset.py \
  --dataset CIFAR10 \
  --clients 20 \
  --num_classes 10 \
  --partition dir \
  --class_per_client 2 \
  --train_perc 0.8 \
  --alpha 0.1 \
  --niid true
```

The raw data and partitions are saved under `dataset_utils/data/CIFAR10/`. The `partition_manifest.json` file records the parameters. The simulation must use the same `--clients`, `--class_per_client`, and `--alpha` values used during generation.

To validate the partitions before training:

```bash
python3 check_dataset_partitions.py \
  --dataset CIFAR10 --clients 20 --class_per_client 2 --alpha 0.1 --check_raw
```

Change the dataset and number of classes as needed: MNIST has 10 classes, EMNIST Balanced has 47, and GTSRB has 43. See [DATASETS.md](DATASETS.md) for download, directory, and manual setup details.

### 3. Run FedAvg

```bash
python3 simulation.py \
  --dataset CIFAR10 \
  --model CNN_1 \
  --strategy FedAVG \
  --type torch \
  --clients 20 \
  --classes 10 \
  --round 10 \
  --epochs 1 \
  --fraction_fit 0.3 \
  --poc 0.3 \
  --aggregation_method None \
  --non-iid True \
  --class_per_client 2 \
  --alpha 0.1 \
  --new_clients False \
  --new_clients_train False \
  --compression_method no
```

### 4. Run FedPredict

Use the same configuration and partition to compare FedPredict with FedAvg. Set `--T` to match the number of rounds specified by `--round`.

```bash
python3 simulation.py \
  --dataset CIFAR10 \
  --model CNN_1 \
  --strategy FedPredict \
  --type torch \
  --clients 20 \
  --classes 10 \
  --round 10 \
  --epochs 1 \
  --fraction_fit 0.3 \
  --poc 0.3 \
  --aggregation_method None \
  --non-iid True \
  --class_per_client 2 \
  --alpha 0.1 \
  --T 10 \
  --new_clients False \
  --new_clients_train False \
  --compression_method no
```

Results are saved under `logs/` and organized by strategy, dataset, model, and simulation parameters. Keep these parameters the same when comparing strategies. To test a different level of heterogeneity, generate a new partition with another `--alpha` value (for example, `1.0`) and pass that same value to the simulation.

## Project structure - main components

Each strategy is evaluated through `simulation.py`, which creates the clients and server for the selected strategy and configuration.
FedLTA can also generate visualizations to help analyze results (see the `analysis` directory).

    ├── analysis 			# Tables and plots creation - Folder
    ├── client 			# Client-side code - Folder
    │   ├── client_tf		# Client-side code for TensorFlow - Folder
    │   ├── client_torch		# Client-side code for PyTorch - Folder
    ├── data			# Datasets - Folder
    ├── dataset_utils_torch.py	# Dataset utilities for PyTorch
    ├── exc_all.sh			# Executes all the experiments
    ├── exc_joint_plot.sh		# Generates joint plots 
    ├── exec_simulation.py		# Executes the selected experiment
    ├── execution_log		# Contains the terminal logs of each executed experiment - Folder
    ├── log_exc_all.txt
    ├── logs			# Contains the results of each executed experiment - Folder
    ├── model_definition_tf.py	# Deep learning models in TensorFlow
    ├── model_definition_torch.py	# Deep learning models in PyTorch
    ├── push_logs.sh		# Pushes the generated logs to GitHub 
    ├── server			# Server-side code
    │   ├── common_base_server	# Common base server code (i.e., it is independent of Tensorflow and PyTorch) - Folder
    │   ├── server_tf		# TensorFlow-specific implementations of servers - Folder
    │   └── server_torch		# PyTorch-specific implementations of servers - Folder
    ├── simulation.py		# Main file. Executes the selected strategy in the Federated Learning under the specified setting




## Arguments for `simulation.py`
- `--clients` `-c`: Total number of clients
- `--strategy` `-s`: Strategy to simulate (e.g., FedAvg, FedProto, FedPer, FedAvgM, or FedPredict)
- `--aggregation_method` `-a`: Parameter aggregation or client selection method (e.g., `None` or `POC`)
- `--model` `-m`: Machine learning model (e.g., DNN, CNN, or Logistic Regression)
- `--dataset` `-d`: Dataset used (e.g., MNIST or CIFAR10)
- `--epochs` `-e`: Number of local epochs per round
- `--round` `-r`: Number of communication rounds
- `--poc`: Client selection percentage used by supported aggregation methods
- `--decay`: Decay factor for FedLTA
- `--non-iid`: Whether to use a non-IID distribution (`True` or `False`)
- `--classes`: Number of classes
- `--new_clients`: Whether to add new clients after a specific number of rounds
- `--new_clients_train`: Whether to train new clients (`True` or `False`)
