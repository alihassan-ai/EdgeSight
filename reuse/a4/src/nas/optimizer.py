"""
NAS Search Strategies:
1. Bayesian Optimization using Optuna (TPE Sampler)
2. Evolutionary Architecture Search (Tournament selection, mutation)
"""

import json
import os
import random
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from .search_space import SEARCH_SPACE_CONFIG, sample_random_architecture
from .evaluator import evaluate_candidate_architecture, EdgeHardwareConstraints


def run_optuna_nas_search(
    train_loader,
    val_loader,
    n_trials: int = 15,
    constraints: EdgeHardwareConstraints = None,
    device: str = "cpu",
    output_dir: str = "./results",
):
    """
    Executes Bayesian Optimization Neural Architecture Search using Optuna.
    Saves:
    - results/nas_search_history.csv
    - results/nas_best_architecture.json
    """
    os.makedirs(output_dir, exist_ok=True)
    if constraints is None:
        constraints = EdgeHardwareConstraints()

    history = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    print(f"\n{'='*70}")
    print(f"--> [NAS] Starting Bayesian Optimization NAS Search via Optuna ({n_trials} trials)")
    print(f"    Deployment Constraints: Max Latency={constraints.max_latency_ms}ms, Max Size={constraints.max_size_mb}MB")
    print(f"{'='*70}\n")

    def objective(trial):
        depth = trial.suggest_int("depth", 2, 4)
        base_channels = trial.suggest_categorical("base_channels", [16, 24, 32])
        growth = trial.suggest_categorical("growth", [1.5, 2.0])
        kernel_size = trial.suggest_categorical("kernel_size", [3, 5])
        block_type = trial.suggest_categorical("block_type", ["depthwise_separable", "standard_conv"])
        activation = trial.suggest_categorical("activation", ["relu", "relu6", "leaky_relu"])
        input_resolution = trial.suggest_categorical("input_resolution", [28, 32])

        channels = []
        ch = base_channels
        for i in range(depth):
            channels.append(int(ch))
            ch = int(ch * growth)

        config = {
            "depth": depth,
            "channels": channels,
            "kernel_size": kernel_size,
            "block_type": block_type,
            "activation": activation,
            "input_resolution": input_resolution,
        }

        eval_res = evaluate_candidate_architecture(
            config, train_loader, val_loader, constraints=constraints, device=device, fast_epochs=1
        )

        trial_record = {
            "trial_id": trial.number,
            "strategy": "Optuna-Bayesian",
            "depth": depth,
            "channels": str(channels),
            "kernel_size": kernel_size,
            "block_type": block_type,
            "activation": activation,
            "input_resolution": input_resolution,
            "status": eval_res["status"],
            "rejection_reason": eval_res["rejection_reason"],
            "size_mb": round(eval_res["size_mb"], 3),
            "latency_ms": round(eval_res["latency_sample_ms"], 3),
            "peak_memory_mb": round(eval_res["peak_memory_mb"], 2),
            "params": eval_res["total_params"],
            "val_acc": round(eval_res["val_acc"], 2),
            "fitness_score": round(eval_res["fitness_score"], 2),
        }
        history.append(trial_record)

        print(
            f"Trial {trial.number:2d} | Status: {eval_res['status']:8s} | "
            f"Block: {block_type:19s} | K={kernel_size} D={depth} Res={input_resolution} | "
            f"Size: {eval_res['size_mb']:5.2f}MB | Latency: {eval_res['latency_sample_ms']:5.2f}ms | "
            f"Val Acc: {eval_res['val_acc']:5.2f}% | Score: {eval_res['fitness_score']:6.2f}"
        )

        return eval_res["fitness_score"]

    study.optimize(objective, n_trials=n_trials)

    # Convert search history to DataFrame & CSV
    history_df = pd.DataFrame(history)
    csv_path = os.path.join(output_dir, "nas_search_history.csv")
    history_df.to_csv(csv_path, index=False)
    print(f"\n[NAS] Saved complete search history to {csv_path}")

    # Extract best accepted architecture
    accepted_df = history_df[history_df["status"] == "ACCEPTED"]
    if not accepted_df.empty:
        best_row = accepted_df.sort_values(by="fitness_score", ascending=False).iloc[0]
        best_trial_num = int(best_row["trial_id"])
        best_params = study.trials[best_trial_num].params
    else:
        # Fallback to trial with highest score
        best_row = history_df.sort_values(by="fitness_score", ascending=False).iloc[0]
        best_trial_num = int(best_row["trial_id"])
        best_params = study.trials[best_trial_num].params

    depth = best_params["depth"]
    base_ch = best_params["base_channels"]
    growth = best_params["growth"]
    channels = []
    ch = base_ch
    for _ in range(depth):
        channels.append(int(ch))
        ch = int(ch * growth)

    best_config = {
        "depth": depth,
        "channels": channels,
        "kernel_size": best_params["kernel_size"],
        "block_type": best_params["block_type"],
        "activation": best_params["activation"],
        "input_resolution": best_params["input_resolution"],
        "best_fitness_score": float(best_row["fitness_score"]),
        "best_val_acc": float(best_row["val_acc"]),
        "best_latency_ms": float(best_row["latency_ms"]),
        "best_size_mb": float(best_row["size_mb"]),
    }

    best_json_path = os.path.join(output_dir, "nas_best_architecture.json")
    with open(best_json_path, "w") as f:
        json.dump(best_config, f, indent=4)
    print(f"[NAS] Best architecture configuration saved to {best_json_path}")

    return best_config, history_df


def run_evolutionary_nas_search(
    train_loader,
    val_loader,
    population_size: int = 6,
    num_generations: int = 3,
    constraints: EdgeHardwareConstraints = None,
    device: str = "cpu",
    output_dir: str = "./results",
):
    """
    Executes Evolutionary Architecture Search:
    - Initializes random population
    - Evaluates population with hardware constraints
    - Selects top individuals and mutates configurations over generations
    """
    os.makedirs(output_dir, exist_ok=True)
    if constraints is None:
        constraints = EdgeHardwareConstraints()

    history = []
    population = [sample_random_architecture() for _ in range(population_size)]
    best_config = None
    best_score = -float("inf")

    trial_counter = 0
    for gen in range(num_generations):
        print(f"\n--- [Evolutionary NAS] Generation {gen + 1}/{num_generations} ---")
        scored_pop = []

        for ind in population:
            trial_counter += 1
            eval_res = evaluate_candidate_architecture(
                ind, train_loader, val_loader, constraints=constraints, device=device, fast_epochs=1
            )
            score = eval_res["fitness_score"]
            scored_pop.append((ind, score, eval_res))

            history.append({
                "trial_id": trial_counter,
                "strategy": "Evolutionary",
                "generation": gen + 1,
                "depth": ind["depth"],
                "channels": str(ind["channels"]),
                "kernel_size": ind["kernel_size"],
                "block_type": ind["block_type"],
                "activation": ind["activation"],
                "input_resolution": ind["input_resolution"],
                "status": eval_res["status"],
                "rejection_reason": eval_res["rejection_reason"],
                "size_mb": round(eval_res["size_mb"], 3),
                "latency_ms": round(eval_res["latency_sample_ms"], 3),
                "peak_memory_mb": round(eval_res["peak_memory_mb"], 2),
                "params": eval_res["total_params"],
                "val_acc": round(eval_res["val_acc"], 2),
                "fitness_score": round(score, 2),
            })

            if score > best_score and eval_res["status"] == "ACCEPTED":
                best_score = score
                best_config = ind

        # Sort and select top survivors
        scored_pop.sort(key=lambda x: x[1], reverse=True)
        survivors = [x[0] for x in scored_pop[: max(2, population_size // 2)]]

        # Mutate to form next generation
        new_pop = list(survivors)
        while len(new_pop) < population_size:
            parent = random.choice(survivors)
            child = dict(parent)
            mutation_choice = random.choice(["kernel_size", "activation", "block_type", "input_resolution"])
            if mutation_choice == "kernel_size":
                child["kernel_size"] = 5 if child["kernel_size"] == 3 else 3
            elif mutation_choice == "activation":
                child["activation"] = random.choice(["relu", "relu6", "leaky_relu"])
            elif mutation_choice == "block_type":
                child["block_type"] = "standard_conv" if child["block_type"] == "depthwise_separable" else "depthwise_separable"
            elif mutation_choice == "input_resolution":
                child["input_resolution"] = random.choice([28, 32])
            new_pop.append(child)
        population = new_pop

    history_df = pd.DataFrame(history)
    csv_path = os.path.join(output_dir, "nas_search_history.csv")
    history_df.to_csv(csv_path, index=False)

    if best_config is None and len(population) > 0:
        best_config = population[0]

    best_json_path = os.path.join(output_dir, "nas_best_architecture.json")
    with open(best_json_path, "w") as f:
        json.dump(best_config, f, indent=4)

    return best_config, history_df

