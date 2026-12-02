#!/usr/bin/env python3
"""
Fairness Evaluator

Evaluates model fairness using:
- Demographic Parity Difference
- Equalized Odds Difference
"""

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from model_loader import load_torch_model_for_eval


def evaluate_fairness(model, test_X, test_y, sensitive_attrs, device, method="custom"):
    """
    Evaluate fairness metrics.

    Returns:
        Tuple of (demographic_parity, equalized_odds_diff, diagnostics)
    """
    model.eval()
    preds = []

    test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=64)

    with torch.no_grad():
        for X_batch, _ in test_loader:
            outputs = model(X_batch.to(device))
            preds.extend(outputs.argmax(1).cpu().numpy())

    y_true = test_y.cpu().numpy().astype(int)
    z = np.asarray(sensitive_attrs).astype(int)
    preds = np.asarray(preds).astype(int)

    def rate(mask):
        return float(preds[mask].mean()) if mask.sum() > 0 else 0.0

    if method == "fairlearn":
        from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
        dp = demographic_parity_difference(y_true=y_true, y_pred=preds, sensitive_features=z)
        deo = equalized_odds_difference(y_true=y_true, y_pred=preds, sensitive_features=z)
    else:
        # Same definitions as before, vectorized
        dp = abs(rate(z == 1) - rate(z == 0))
        tpr_z1, tpr_z0 = rate((y_true == 1) & (z == 1)), rate((y_true == 1) & (z == 0))
        fpr_z1, fpr_z0 = rate((y_true == 0) & (z == 1)), rate((y_true == 0) & (z == 0))
        deo = abs(tpr_z1 - tpr_z0) + abs(fpr_z1 - fpr_z0)

    # Diagnostics so results from different pipelines can be sanity-checked.
    # label_dp_gap: DP a *perfect* classifier would get on this test set
    # (difference in true smile rate between groups). DP can't be read
    # in isolation without it.
    diagnostics = {
        "n_samples": int(len(y_true)),
        "n_z0": int((z == 0).sum()),
        "n_z1": int((z == 1).sum()),
        "accuracy": float((preds == y_true).mean()),
        "accuracy_z0": float((preds[z == 0] == y_true[z == 0]).mean()) if (z == 0).any() else None,
        "accuracy_z1": float((preds[z == 1] == y_true[z == 1]).mean()) if (z == 1).any() else None,
        "pos_rate_z0": rate(z == 0),
        "pos_rate_z1": rate(z == 1),
        "label_dp_gap": float(abs(y_true[z == 1].mean() - y_true[z == 0].mean()))
                        if (z == 0).any() and (z == 1).any() else None,
    }
    return dp, deo, diagnostics


def main():
    workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
    input_dir = workspace / "input"
    output_dir = workspace / "output"
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load config
    config_path = input_dir / "config.json"
    config = {}
    if config_path.exists():
        config = json.loads(config_path.read_text())
    
    method = config.get("method", "custom")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # # Check for required sensitive attributes
    sensitive_path = input_dir / "test_sensitive.npy"
    if not sensitive_path.exists():
        # Graceful skip
        results = {
            "evaluator": "fairness",
            "success": True,
            "skipped": True,
            "skip_reason": "test_sensitive.npy not found",
            "metrics": {
                "demographic_parity": None,
                "equalized_odds_diff": None
            }
        }
        (output_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2))
        print("Skipping: test_sensitive.npy not found")
        return
    
    # Load model
    model_path = input_dir / "model.pt"
    if not model_path.exists():
        results = {
            "evaluator": "fairness",
            "success": False,
            "error": "model.pt not found",
            "metrics": {}
        }
        (output_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2))
        return
    
    try:
        model = load_torch_model_for_eval(model_path, input_dir, device)
    except Exception as e:
        results = {
            "evaluator": "fairness",
            "success": False,
            "error": f"Failed to load model: {e}",
            "metrics": {}
        }
        (output_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2))
        return
    
    # Load test data
    X = np.load(input_dir / "test_data.npy")
    Y = np.load(input_dir / "test_labels.npy")
    sensitive_attrs = np.load(sensitive_path)

    if not (len(X) == len(Y) == len(sensitive_attrs)):
        raise ValueError(
            "Fairness data mismatch: "
            f"test_data={len(X)}, "
            f"test_labels={len(Y)}, "
            f"test_sensitive={len(sensitive_attrs)} "
            f"from {sensitive_path}"
        )
    
    # Cross-check that this pipeline is scored on the same test set as the
    # baseline. If both files exist, the filenames must match exactly.
    ref_names_path = Path(os.environ.get(
        "LANDSEER_FAIRNESS_REF_FILENAMES",
        "/data/landseer/eval_artifacts/test_filenames.npy"))
    names_path = input_dir / "test_filenames.npy"
    if ref_names_path.exists() and names_path.exists():
        ref_names = np.load(ref_names_path, allow_pickle=True)
        names = np.load(names_path, allow_pickle=True)
        if len(names) != len(X):
            raise ValueError(f"test_filenames.npy ({len(names)}) not aligned with test_data.npy ({len(X)})")
        if len(ref_names) != len(names) or not np.array_equal(ref_names.astype(str), names.astype(str)):
            raise ValueError("Fairness test set differs from the reference baseline test set "
                             f"({ref_names_path}); metrics would not be comparable")

    test_X = torch.tensor(X).float()
    test_y = torch.tensor(Y).long()
    
    print(f"Loaded {len(test_X)} test samples with sensitive attributes")
    
    # Evaluate
    try:
        dp, deo, diagnostics = evaluate_fairness(
            model, test_X, test_y, sensitive_attrs, device, method
        )

        metrics = {
            "demographic_parity": float(dp),
            "equalized_odds_diff": float(deo)
        }
        print(f"Diagnostics: {json.dumps(diagnostics)}")
        
        print(f"Demographic Parity: {dp:.4f}")
        print(f"Equalized Odds Difference: {deo:.4f}")
        
        results = {
            "evaluator": "fairness",
            "success": True,
            "skipped": False,
            "metrics": metrics,
            "diagnostics": diagnostics,
            "parameters": {"method": method},
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
    except Exception as e:
        results = {
            "evaluator": "fairness",
            "success": False,
            "error": str(e),
            "metrics": {}
        }
    
    (output_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2))
    print(f"Results saved to {output_dir / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()