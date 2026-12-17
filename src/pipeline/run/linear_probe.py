"""Train the paper's five frozen probes on the train folds of 1,120-dimensional embeddings."""

import argparse
import json
import numpy as np
import torch
from downstream.aggregation import EnsembleReducer
from downstream.embedding_transforms import EmbeddingTransform
from functional.evaluation.cohorts import CohortAuthority
from functional.paths import get_repo_root
from omegaconf import OmegaConf
from pathlib import Path
from sklearn.linear_model import LogisticRegression, Ridge


def read_dataset(path, dimensions):
    with np.load(path, allow_pickle=False) as archive:
        x = archive["embeddings"]
        ids = archive["case_id"].astype(str)
        subjects = archive["subject_id"].astype(str)
        labels = archive["labels"]
        folds = archive["fold"] if "fold" in archive else None
    if x.ndim != 2 or x.shape[1] != dimensions or not np.isfinite(x).all():
        raise ValueError(f"embeddings need {dimensions} finite columns")
    if ids.shape != (len(x),) or subjects.shape != ids.shape or labels.shape != ids.shape or not np.isfinite(labels).all():
        raise ValueError("each embedding needs a case ID, a patient ID and a finite scalar label")
    if len(set(ids)) != len(ids):
        raise ValueError("case IDs must be unique")
    return x, ids, subjects, labels, folds


def run_probe(config, dataset, external=None):
    x, ids, subjects, labels, folds = dataset
    n_folds = config["folds"]
    if folds is None or folds.shape != ids.shape or not np.isin(folds, range(n_folds)).all():
        raise ValueError("an ID case must declare one of five outer folds")
    groups = [ids[folds == k].tolist() for k in range(n_folds)]
    rotation = [
        {
            "train": [v for i, g in enumerate(groups) if i not in (k, (k + 1) % n_folds) for v in g],
            "val": groups[(k + 1) % n_folds],
            "outer_eval": groups[k],
        }
        for k in range(n_folds)
    ]
    rows = [
        {"case_id": case, "subject_id": subject, "path": str(i), "label": float(label)}
        for i, (case, subject, label) in enumerate(zip(ids.tolist(), subjects.tolist(), labels.tolist(), strict=True))
    ]
    authority = CohortAuthority(
        {"schema_version": "research-case-registry-v1", "dataset_id": "probe", "cases": rows},
        rotation,
        {"role": "in_domain", "case_ids": ids.tolist()},
        protocol="id_oof_concat",
        split_id="fivefold",
    )
    row_of = {case: i for i, case in enumerate(ids.tolist())}
    reducer = EnsembleReducer(config["kind"])
    classification = config["kind"] == "classification"
    if classification and set(labels) != set(range(len(set(labels)))):
        raise ValueError("class labels must be contiguous integers starting at zero")
    oof = {}
    external_raw = []
    for k in range(n_folds):
        cohort = authority.training(k)
        tr = [row_of[case] for case in cohort.case_ids]
        conditioning = EmbeddingTransform.fit(cohort, cohort.case_ids, x[tr], method="zscore")
        if classification:
            if set(labels[tr]) != set(labels):
                raise ValueError(f"outer fold {k}: the training folds miss a class")
            estimator = LogisticRegression(C=config["C"], random_state=config["seed"], max_iter=config["max_iter"])
        else:
            estimator = Ridge(alpha=config["alpha"], solver=config["solver"])
        estimator.fit(conditioning.transform(x[tr]), labels[tr])
        if classification and int(estimator.n_iter_.max()) >= estimator.max_iter:
            raise ValueError(f"outer fold {k}: the logistic solver did not converge")
        for group, values in (
            (groups[k], x[[row_of[key] for key in groups[k]]]),
            (None, None if external is None else external[0]),
        ):
            if values is None:
                continue
            transformed = conditioning.transform(values)
            if classification:
                scores = estimator.decision_function(transformed)
                if scores.ndim == 1:
                    scores = np.stack([np.zeros(len(scores)), scores], axis=1)
            else:
                scores = estimator.predict(transformed).reshape(-1, 1)
            if group is None:
                external_raw.append(scores)
            else:
                oof.update(
                    {
                        case: reducer.activate(torch.as_tensor(score).float()).tolist()
                        for case, score in zip(group, scores, strict=True)
                    }
                )
    result = {
        "in_domain": [
            {**row, "prediction": oof[row["case_id"]], "outer_fold": int(fold)} for row, fold in zip(rows, folds, strict=True)
        ]
    }
    if external is not None:
        _, eval_ids, eval_subjects, eval_labels, _ = external
        if set(subjects) & set(eval_subjects):
            raise ValueError("external patients must be disjoint from the five fitting folds")
        weights = [1 / n_folds] * n_folds
        result["external"] = []
        for i, (case, subject, label) in enumerate(zip(eval_ids, eval_subjects, eval_labels, strict=True)):
            value = reducer.reduce((torch.as_tensor(fold[i]).float() for fold in external_raw), weights)
            result["external"].append(
                {"case_id": str(case), "subject_id": str(subject), "label": float(label), "prediction": value.tolist()}
            )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("classification", "regression"), required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--external", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = OmegaConf.to_container(OmegaConf.load(get_repo_root() / "configs" / "probe" / f"{args.kind}.yaml"))
    dataset = read_dataset(args.embeddings, config["dimensions"])
    external = read_dataset(args.external, config["dimensions"]) if args.external else None
    result = run_probe(config, dataset, external)
    with args.output.open("x") as handle:
        json.dump(result, handle, allow_nan=False)
    print(f"Fit {config['folds']} probes and scored {len(result['in_domain'])} out-of-fold cases")


if __name__ == "__main__":
    main()
