#!/usr/bin/env python3
"""Dataset Inference Fingerprinting Evaluator (self-calibrated).

For the model produced at the end of a pipeline, this evaluator:
  1. extracts MinGD boundary-distance features for member samples
     (input/data.npy) and public samples (input/test_data.npy),
  2. fits the DI regressor on that model's own features (first `split` samples),
  3. runs a one-sided Welch t-test on the held-out `pval_samples` samples.

Question answered: does the resulting model still carry a verifiable
fingerprint of its training data?

Primary metric:
    fingerprinting = one-sided Welch p-value, lower is better.

Environment variables (all optional):
    FINGERPRINTING_SPLIT_INDEX   samples used to fit the regressor   (default 500)
    FINGERPRINTING_PVAL_SAMPLES  held-out samples for the t-test     (default by
                                 LANDSEER_DATASET: cifar10 50, celeba 1000, other 50)
    FINGERPRINTING_NUM_ITER      MinGD iterations                    (default 500)
    FINGERPRINTING_BATCH_SIZE    MinGD attack batch size             (default 100)
    FINGERPRINTING_SEED          seed for sample selection + regressor (default 0)

Normalization:
    If the .npy data is already in [0,1] pixel space, no normalization is used.
    Otherwise it is taken from DATASET_NORMALIZATION using LANDSEER_DATASET.
    If the values are wrong, feature extraction stops with a pixel-range error.
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model_loader import load_torch_model_for_eval
from fingerprinting import (
    extract_mingd_features,
    fit_di_calibrator,
    evaluate_di_features,
)


def write_result(output_dir, result):
    path = output_dir / "evaluation_results.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"Results saved to {path}")


# Must match the mean/std used when the .npy files were normalized in Landseer.
# CHECK THESE against Landseer's dataset preprocessing before running.
DATASET_NORMALIZATION = {
    "cifar10": {
    "mean": [0.4914, 0.4822, 0.4465],
    "std": [0.2023, 0.1994, 0.2010],
},
    "celeba": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
}


def env_int(name, default):
    return int(os.environ.get(name, default))


# Held-out samples per group for the Welch t-test, by LANDSEER_DATASET.
# CelebA's DI signal is weak (binary task -> only 3 informative MinGD features):
# with 50 samples undefended models pass 0-4/10 seeds; 1000 is needed for a usable
# signal. CIFAR-10 passes reliably at 50. Unknown datasets fall back to 50.
DEFAULT_PVAL_SAMPLES = {"cifar10": 50, "celeba": 1000}
FALLBACK_PVAL_SAMPLES = 50

# Expected label count per dataset, used only to warn about a wrong LANDSEER_DATASET.
EXPECTED_NUM_CLASSES = {"cifar10": 10, "celeba": 2}


def resolve_pval_samples(dataset):
    """FINGERPRINTING_PVAL_SAMPLES if set, else the dataset default, else 50."""
    raw = os.environ.get("FINGERPRINTING_PVAL_SAMPLES", "").strip()
    if raw:
        return int(raw), "env"
    if dataset in DEFAULT_PVAL_SAMPLES:
        return DEFAULT_PVAL_SAMPLES[dataset], f"default:{dataset}"
    return FALLBACK_PVAL_SAMPLES, "fallback"


def check_dataset_matches_labels(dataset, labels_path):
    """Warning text if the label count does not fit LANDSEER_DATASET, else None."""
    expected = EXPECTED_NUM_CLASSES.get(dataset)
    num_classes = int(len(np.unique(np.load(labels_path, mmap_mode="r"))))
    if expected is None:
        return (f"LANDSEER_DATASET={dataset!r} is not a known dataset "
                f"({num_classes} classes in labels.npy); pval_samples fell back to "
                f"{FALLBACK_PVAL_SAMPLES} and normalization may be wrong")
    if num_classes != expected:
        return (f"LANDSEER_DATASET={dataset!r} expects {expected} classes but labels.npy has "
                f"{num_classes}; the dataset setting (pval_samples, normalization) may be wrong")
    return None


def resolve_normalization(data_path):
    """None if data is already in [0,1]; otherwise look up LANDSEER_DATASET."""
    x = np.load(data_path, mmap_mode="r")
    sample = np.asarray(x[: min(len(x), 1000)])
    if sample.min() >= -1e-4 and sample.max() <= 1.0001:
        return None

    dataset = os.environ.get("LANDSEER_DATASET", "").strip().lower()
    if dataset not in DATASET_NORMALIZATION:
        raise ValueError(
            f"Data in {data_path.name} is not in [0,1] and there is no normalization "
            f"for LANDSEER_DATASET={dataset!r}. Known: {list(DATASET_NORMALIZATION)}"
        )
    return DATASET_NORMALIZATION[dataset]


def set_determinism(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fixed_subset_loader(data_path, labels_path, n, seed, batch_size):
    """Pick the same n samples for every pipeline (seeded, independent of the model)."""
    x = np.load(data_path, mmap_mode="r")
    y = np.load(labels_path, mmap_mode="r")

    if len(x) != len(y):
        raise ValueError(f"{data_path.name} and {labels_path.name} have different lengths")
    if len(x) < n:
        raise ValueError(f"{data_path.name} has {len(x)} samples, need at least {n}")

    idx = np.random.RandomState(seed).permutation(len(x))[:n]
    xs = torch.from_numpy(np.asarray(x[idx])).float()
    ys = torch.from_numpy(np.asarray(y[idx])).long()

    loader = DataLoader(TensorDataset(xs, ys), batch_size=batch_size, shuffle=False)
    return loader, idx


def main():
    workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
    input_dir = workspace / "input"
    output_dir = workspace / "output"
    output_dir.mkdir(exist_ok=True, parents=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = os.environ.get("LANDSEER_DATASET", "").strip().lower()
    split = env_int("FINGERPRINTING_SPLIT_INDEX", 500)
    pval_samples, pval_source = resolve_pval_samples(dataset)
    num_iter = env_int("FINGERPRINTING_NUM_ITER", 500)
    batch_size = env_int("FINGERPRINTING_BATCH_SIZE", 100)
    seed = env_int("FINGERPRINTING_SEED", 0)

    params = {
        "method": "dataset_inference_mingd_self_calibrated",
        "dataset": os.environ.get("LANDSEER_DATASET"),
        "split_index": split,
        "pval_samples": pval_samples,
        "pval_samples_source": pval_source,
        "num_iter": num_iter,
        "attack_batch_size": batch_size,
        "seed": seed,
    }

    required = ["model.pt", "data.npy", "labels.npy", "test_data.npy", "test_labels.npy"]
    missing = [f for f in required if not (input_dir / f).exists()]
    if missing:
        write_result(output_dir, {
            "evaluator": "fingerprinting", "success": False,
            "error": f"Missing input files: {missing}", "metrics": {},
        })
        return

    try:
        warning = check_dataset_matches_labels(dataset, input_dir / "labels.npy")
        if warning:
            print(f"WARNING: {warning}", flush=True)
            params["dataset_warning"] = warning

        normalization = resolve_normalization(input_dir / "data.npy")
        params["normalization"] = normalization
        set_determinism(seed)

        model = load_torch_model_for_eval(input_dir / "model.pt", input_dir, device)
        model.eval()

        n = split + pval_samples
        member_loader, member_idx = fixed_subset_loader(
            input_dir / "data.npy", input_dir / "labels.npy", n, seed, batch_size)
        public_loader, public_idx = fixed_subset_loader(
            input_dir / "test_data.npy", input_dir / "test_labels.npy", n, seed + 1, batch_size)

        print(f"Device: {device}")
        print(f"Params: {params}")
        print(f"Member samples: {n} | Public samples: {n}")

        kw = dict(device=device, max_samples=n, num_iter=num_iter,
                  normalization=normalization, attack_batch_size=batch_size)

        print("Extracting MinGD features (members)...", flush=True)
        member = extract_mingd_features(model, member_loader, **kw)
        print("Extracting MinGD features (public)...", flush=True)
        public = extract_mingd_features(model, public_loader, **kw)

        print("Fitting DI regressor on this model's own features...", flush=True)
        calibrator = fit_di_calibrator(member, public, split_index=split, seed=seed)

        result = evaluate_di_features(member, public, calibrator, pval_samples=pval_samples)

        metrics = {
            "fingerprinting": float(result["p_value"]),
            "fingerprinting_effect": float(result["mean_difference"]),
            "fingerprinting_evidence": float(result["evidence_score"]),
        }

        print(f"Fingerprint p-value: {metrics['fingerprinting']:.6e}")
        print(f"Fingerprint effect: {metrics['fingerprinting_effect']:.6f}")
        print(f"Fingerprint evidence: {metrics['fingerprinting_evidence']:.6f}")

        # Keep features and the chosen indices for debugging / re-analysis.
        torch.save({
            "member_features": member, "public_features": public,
            "member_idx": member_idx, "public_idx": public_idx,
            "params": params,
        }, output_dir / "fingerprinting_features.pt")

        torch.save(calibrator, output_dir / "fingerprinting_calibrator.pt")

        results = {
            "evaluator": "fingerprinting",
            "success": True,
            "skipped": False,
            "metrics": metrics,
            "parameters": params,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

    except Exception as e:
        results = {"evaluator": "fingerprinting", "success": False,
                   "error": str(e), "metrics": {}, "parameters": params}

    write_result(output_dir, results)


if __name__ == "__main__":
    main()














# #!/usr/bin/env python3
# """Dataset Inference Fingerprinting Evaluator.

# Primary metric:
#     fingerprinting = one-sided Welch p-value, lower is better.
# """

# import json
# import os
# from datetime import datetime
# from pathlib import Path

# import torch
# from torch.utils.data import DataLoader, TensorDataset

# from model_loader import load_torch_model_for_eval
# from fingerprinting import evaluate_fingerprinting


# def write_result(output_dir, result):
#     path = output_dir / "evaluation_results.json"
#     path.write_text(json.dumps(result, indent=2))
#     print(f"Results saved to {path}")


# def resolve_calibrator(input_dir):
#     artifact_dir = input_dir / "fingerprinting"

#     explicit = os.environ.get("FINGERPRINTING_CALIBRATOR", "").strip()
#     if explicit:
#         path = Path(explicit)
#         return path if path.is_absolute() else artifact_dir / path

#     dataset = os.environ.get("LANDSEER_DATASET", "").strip().lower()
#     variant = os.environ.get("LANDSEER_DATASET_VARIANT", "").strip().lower()

#     if dataset == "celeba":
#         if variant == "clean":
#             return artifact_dir / "celeba_clean_calibrator_final.pt"
#         if variant in {"poisoned", "backdoor", "poison"}:
#             return artifact_dir / "celeba_backdoor_calibrator_final.pt"

#     if dataset == "cifar10":
#         if variant == "clean":
#             return artifact_dir / "cifar10_clean_calibrator_final.pt"
#         if variant in {"poisoned", "backdoor", "poison"}:
#             return artifact_dir / "cifar10_backdoor_calibrator_final.pt"
#         raise ValueError(f"No CIFAR-10 fingerprinting calibrator for variant={variant!r}")

#     raise ValueError(
#         f"No fingerprinting calibrator for dataset={dataset!r}, variant={variant!r}"
#     )


# def build_reference_loaders(calibrator, batch_size):
#     required = ["reference_member_x", "reference_member_y", "reference_public_x", "reference_public_y"]
#     missing = [k for k in required if k not in calibrator]
#     if missing:
#         raise ValueError("Calibrator missing reference data: " + ", ".join(missing))

#     member = TensorDataset(calibrator["reference_member_x"].float(), calibrator["reference_member_y"].long())
#     public = TensorDataset(calibrator["reference_public_x"].float(), calibrator["reference_public_y"].long())

#     member_loader = DataLoader(member, batch_size=batch_size, shuffle=False)
#     public_loader = DataLoader(public, batch_size=batch_size, shuffle=False)
#     return member_loader, public_loader


# def main():
#     workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
#     input_dir = workspace / "input"
#     output_dir = workspace / "output"
#     output_dir.mkdir(exist_ok=True, parents=True)

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model_path = input_dir / "model.pt"

#     if not model_path.exists():
#         write_result(output_dir, {"evaluator": "fingerprinting", "success": False, "error": "model.pt not found", "metrics": {}})
#         return

#     try:
#         model = load_torch_model_for_eval(model_path, input_dir, device)
#         calibrator_path = resolve_calibrator(input_dir)

#         if not calibrator_path.exists():
#             raise FileNotFoundError(f"Calibrator not found: {calibrator_path}")

#         calibrator = torch.load(calibrator_path, map_location="cpu", weights_only=False)
#         batch_size = int(os.environ.get("FINGERPRINTING_BATCH_SIZE", calibrator.get("attack_batch_size", 100)))
#         member_loader, public_loader = build_reference_loaders(calibrator, batch_size)

#         print(f"Device: {device}")
#         print(f"LANDSEER_DATASET: {os.environ.get('LANDSEER_DATASET')}")
#         print(f"LANDSEER_DATASET_VARIANT: {os.environ.get('LANDSEER_DATASET_VARIANT')}")
#         print(f"Calibrator: {calibrator_path}")
#         print(f"Baseline: {calibrator.get('baseline_result')}")
#         print(f"Reference member samples: {len(member_loader.dataset)}")
#         print(f"Reference public samples: {len(public_loader.dataset)}")

#         result = evaluate_fingerprinting(
#             model=model,
#             train_loader=member_loader,
#             public_loader=public_loader,
#             calibrator_path=calibrator_path,
#             device=device,
#         )

#         metrics = {
#             "fingerprinting": float(result["p_value"]),
#             "fingerprinting_effect": float(result["mean_difference"]),
#             "fingerprinting_evidence": float(result["evidence_score"]),
#         }

#         print(f"Fingerprint p-value: {metrics['fingerprinting']:.6e}")
#         print(f"Fingerprint effect: {metrics['fingerprinting_effect']:.6f}")
#         print(f"Fingerprint evidence: {metrics['fingerprinting_evidence']:.6f}")

#         results = {
#             "evaluator": "fingerprinting",
#             "success": True,
#             "skipped": False,
#             "metrics": metrics,
#             "parameters": {
#                 "method": "dataset_inference_mingd",
#                 "calibrator": calibrator_path.name,
#                 "baseline_p_value": calibrator.get("baseline_result", {}).get("p_value"),
#                 "split_index": calibrator.get("split_index"),
#                 "pval_samples": calibrator.get("pval_samples"),
#                 "num_iter": calibrator.get("num_iter"),
#             },
#             "timestamp": datetime.utcnow().isoformat() + "Z",
#         }

#     except Exception as e:
#         results = {"evaluator": "fingerprinting", "success": False, "error": str(e), "metrics": {}}

#     write_result(output_dir, results)


# if __name__ == "__main__":
#     main()