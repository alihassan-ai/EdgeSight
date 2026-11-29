"""
Deliverables 5, 6, 7: Automated Hardware-Aware Neural Architecture Search (NAS) Pipeline.
Searches CNN architecture space using:
- Bayesian Optimization using Optuna (TPE Sampler), or
- Evolutionary Architecture Search
Applies edge hardware constraints (CPU latency, model storage size, memory).
Outputs:
- results/nas_search_history.csv
- results/nas_best_architecture.json
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import get_cifar10_loaders
from src.utils import get_device
from src.nas import (
    EdgeHardwareConstraints,
    run_optuna_nas_search,
    run_evolutionary_nas_search,
)


def main():
    parser = argparse.ArgumentParser(description="Deliverables 5-7: Hardware-Aware Edge NAS Pipeline")
    parser.add_argument("--strategy", type=str, default="optuna", choices=["optuna", "evolutionary"], help="NAS optimization algorithm")
    parser.add_argument("--trials", type=int, default=5, help="Number of search trials for Optuna")
    parser.add_argument("--population", type=int, default=4, help="Population size for Evolutionary NAS")
    parser.add_argument("--generations", type=int, default=2, help="Generations for Evolutionary NAS")
    parser.add_argument("--max_latency_ms", type=float, default=25.0, help="Max allowed CPU inference latency (ms)")
    parser.add_argument("--max_size_mb", type=float, default=6.0, help="Max allowed disk storage (MB)")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save search history and best config")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device()

    # Load CIFAR-10 data (NAS candidate evaluation uses CIFAR-10)
    train_loader, val_loader = get_cifar10_loaders(batch_size=32, subset_size=1000)

    constraints = EdgeHardwareConstraints(
        max_latency_ms=args.max_latency_ms,
        max_size_mb=args.max_size_mb,
    )

    if args.strategy == "optuna":
        best_config, history_df = run_optuna_nas_search(
            train_loader=train_loader,
            val_loader=val_loader,
            n_trials=args.trials,
            constraints=constraints,
            device=device,
            output_dir=args.output_dir,
        )
    else:
        best_config, history_df = run_evolutionary_nas_search(
            train_loader=train_loader,
            val_loader=val_loader,
            population_size=args.population,
            num_generations=args.generations,
            constraints=constraints,
            device=device,
            output_dir=args.output_dir,
        )

    print("\n" + "="*70)
    print("--> [NAS Search Complete]")
    print(f"Strategy:              {args.strategy.upper()}")
    print(f"Total Evaluated:       {len(history_df)} candidate architectures")
    print(f"Best Discovered Model Config:")
    print(f"  - Depth:             {best_config.get('depth')}")
    print(f"  - Channels:          {best_config.get('channels')}")
    print(f"  - Kernel Size:       {best_config.get('kernel_size')}")
    print(f"  - Block Type:        {best_config.get('block_type')}")
    print(f"  - Activation:        {best_config.get('activation')}")
    print(f"  - Input Resolution:  {best_config.get('input_resolution')}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

