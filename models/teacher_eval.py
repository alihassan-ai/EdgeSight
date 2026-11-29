#!/usr/bin/env python3
"""Evaluate teacher accuracy vs ground truth."""
import json
import csv
from pathlib import Path

def evaluate_teacher(sessions):
    """Evaluate teacher accuracy per session."""
    results = []

    for session in sessions:
        session_dir = Path(f"face_crops/{session}")
        if not session_dir.exists():
            print(f"Session {session} not found, skipping")
            continue

        metadata_path = session_dir / "metadata.json"
        if not metadata_path.exists():
            print(f"Metadata for {session} not found, skipping")
            continue

        with open(metadata_path) as f:
            data = json.load(f)

        # Count correct predictions
        correct = sum(1 for d in data if d["teacher_label"] == d["ground_truth"])
        total = len(data)
        accuracy = correct / total if total > 0 else 0.0

        results.append({
            "session": session,
            "total_samples": total,
            "correct": correct,
            "accuracy": accuracy
        })

        print(f"{session}: {correct}/{total} = {accuracy*100:.1f}% accuracy")

    # Overall
    if results:
        total_correct = sum(r["correct"] for r in results)
        total_samples = sum(r["total_samples"] for r in results)
        overall_acc = total_correct / total_samples if total_samples > 0 else 0.0

        results.append({
            "session": "overall",
            "total_samples": total_samples,
            "correct": total_correct,
            "accuracy": overall_acc
        })

        print(f"Overall: {total_correct}/{total_samples} = {overall_acc*100:.1f}% accuracy")

    # Save
    with open("results/teacher_eval.csv", "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["session", "total_samples", "correct", "accuracy"])
        writer.writeheader()
        writer.writerows(results)

    print("Saved to results/teacher_eval.csv")

if __name__ == "__main__":
    evaluate_teacher(["s1", "s2", "s3"])
