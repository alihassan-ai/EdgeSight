#!/usr/bin/env python3
"""Simulate bandit vs round-robin."""
import numpy as np
import sys
import csv
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from tier1_node.bandit import ThompsonBandit

def simulate(n_slots=2000):
    """Simulate audiences with hidden creative-specific attention probabilities."""
    np.random.seed(42)

    creatives = ["coffee", "phone", "sneaker", "food"]

    # Hidden true probabilities (what we want to learn)
    true_probs = {"coffee": 0.5, "phone": 0.7, "sneaker": 0.4, "food": 0.6}

    # Bandit
    bandit = ThompsonBandit(creatives, "tier1_node/bandit_sim.db", alpha_prior=1.0, beta_prior=1.0)
    bandit_rewards = []
    bandit_cumulative = []

    # Round-robin
    rr_rewards = []
    rr_cumulative = []
    rr_idx = 0

    for slot in range(n_slots):
        # Bandit
        selected, ctx = bandit.select(crowd_count=2, hour=14)
        reward = 1 if np.random.rand() < true_probs[selected] else 0
        bandit.update(selected, ctx, reward)
        bandit_rewards.append(reward)
        bandit_cumulative.append(sum(bandit_rewards))

        # Round-robin
        rr_creative = creatives[rr_idx % len(creatives)]
        rr_reward = 1 if np.random.rand() < true_probs[rr_creative] else 0
        rr_rewards.append(rr_reward)
        rr_cumulative.append(sum(rr_rewards))
        rr_idx += 1

    # Save results
    with open("results/bandit_sim.csv", "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["slot", "bandit_reward", "bandit_cumulative", "rr_reward", "rr_cumulative"])
        for i in range(n_slots):
            writer.writerow([i, bandit_rewards[i], bandit_cumulative[i], rr_rewards[i], rr_cumulative[i]])

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(bandit_cumulative, label="Thompson Sampling", linewidth=2)
    plt.plot(rr_cumulative, label="Round-Robin", linewidth=2, linestyle='--')
    plt.xlabel("Slot")
    plt.ylabel("Cumulative Impressions")
    plt.title("Bandit vs Round-Robin: Cumulative Attention")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/plots/bandit_vs_rr.png", dpi=150)
    print(f"Bandit final: {bandit_cumulative[-1]}, RR final: {rr_cumulative[-1]}")
    print(f"Bandit advantage: +{bandit_cumulative[-1] - rr_cumulative[-1]} impressions")

if __name__ == "__main__":
    simulate()
