import argparse
import os
import random
import time
from pathlib import Path

from dataset_utils.utils import save_dataloaders, save_dataloaders_widsm, save_dataloaders_cologne
from dataset_utils.paths import get_data_root

trainloaders = []
valloaders = []
cli_performances = []
testloader = None


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Use true/false para opções booleanas.")

def parse_arguments():
    argParser = argparse.ArgumentParser()
    argParser.add_argument("--sim_id", help="Simulation identifier", default=0)
    argParser.add_argument("--clients", help="Number of clients", default=10)
    argParser.add_argument("--batch_size", help="Batch size", default=10)
    argParser.add_argument("--data_dir", help="Diretório-base dos dados brutos e particionados", default="dataset_utils/data")
    argParser.add_argument("--dataset", help="Options: CIFAR10, MNIST", default="CIFAR10")
    argParser.add_argument("--num_classes", help="Number of dataset classes to use", default=10)
    argParser.add_argument("--balance", type=str2bool, help="Balancear dados entre clientes", default=False)
    argParser.add_argument("--partition", help="Dataset partition: dir or pat", default="dir")
    argParser.add_argument("--class_per_client", help="Number of classes per client", default=2)
    argParser.add_argument("--train_perc", help="Dataset percentual for train", default=0.8)
    argParser.add_argument("--alpha", help="Dirichlet alpha parameter", default=0.1)
    argParser.add_argument("--niid", type=str2bool, help="Gerar partição não-IID", default=True)

    args = argParser.parse_args()

    # os.environ["dataset"] = args.dataset
    # os.environ["num_classes"] = args.num_classes
    # os.environ["data_dir"] = args.data_dir

    return args


if __name__ == '__main__':
    # Random initializations
    random.seed(0)

    args = parse_arguments()

    # Definido antes de carregar os datasets; o módulo paths resolve caminhos
    # relativos a partir da raiz do projeto, independentemente do cwd.
    os.environ["FL_DATA_ROOT"] = str(Path(args.data_dir).expanduser().resolve() if Path(args.data_dir).expanduser().is_absolute()
                                      else (Path(__file__).resolve().parent / args.data_dir).resolve())
    data_root = get_data_root()
    data_root.mkdir(parents=True, exist_ok=True)
    print(f"Diretório-base dos datasets: {data_root}")

    if args.dataset in ["WISDM-WATCH", "WISDM-P"]:
        save_dataloaders_widsm(args.dataset, int(args.clients),
                     int(args.num_classes),
                     bool(args.niid),
                     bool(args.balance), args.partition,
                     int(args.class_per_client),
                     int(args.batch_size),
                     float(args.train_perc),
                     float(args.alpha),
                     args.data_dir,
                     int(args.sim_id))
    elif args.dataset == 'Cologne':
        save_dataloaders_cologne(args.dataset, int(args.clients),
                               int(args.num_classes),
                               bool(args.niid),
                               bool(args.balance), args.partition,
                               int(args.class_per_client),
                               int(args.batch_size),
                               float(args.train_perc),
                               float(args.alpha),
                               args.data_dir,
                               int(args.sim_id))
    else:
        save_dataloaders(args.dataset, int(args.clients),
                         int(args.num_classes),
                         bool(args.niid),
                         bool(args.balance), args.partition,
                         int(args.class_per_client),
                         int(args.batch_size),
                         float(args.train_perc),
                         float(args.alpha),
                         args.data_dir,
                         int(args.sim_id)
                         )
