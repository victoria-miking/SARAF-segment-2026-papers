"""Minimal adapter to the official SARAF repository and data loaders."""
import argparse
import ast
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SARAF_REPO", ROOT / "external" / "SARAF")).expanduser().resolve()
if not (REPO / "run.py").is_file():
    raise RuntimeError("Set SARAF_REPO to an official SARAF checkout containing run.py.")
sys.path.insert(0, str(REPO))

from models.SARAF import Model as SARAF
from data_provider.data_factory import data_provider
import layers.Retrieval as retrieval

_loader = retrieval.DataLoader


def _bounded_loader(*args, **kwargs):
    kwargs["num_workers"] = 0
    kwargs.pop("prefetch_factor", None)
    return _loader(*args, **kwargs)


retrieval.DataLoader = _bounded_loader


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def config(dataset, horizon, seed):
    entry = next(node for node in ast.parse((REPO / "run.py").read_text()).body
                 if isinstance(node, ast.If))
    statements, started = [], False
    for node in entry.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "parser"
                for target in node.targets):
            started = True
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "args"
                for target in node.targets):
            break
        if started:
            statements.append(node)
    namespace = {"argparse": argparse}
    exec(compile(ast.Module(body=statements, type_ignores=[]), "saraf_parser", "exec"), namespace)
    parser = namespace["parser"]

    if dataset in {"ETTh1", "ETTh2", "ETTm1", "ETTm2", "exchange_rate", "solar_AL"}:
        configured_manifest = Path(os.environ.get(
            "SARAF_EXPERIMENT_MANIFEST", ROOT / "configs" / "experiment_manifest.json"
        )).expanduser()
        if not configured_manifest.is_file():
            configured_manifest = REPO / "reproduction" / "experiment_manifest.json"
        manifest = json.loads(configured_manifest.read_text())
        job = next(item for item in manifest["experiments"]
                   if item["id"] == f"{dataset}_h{horizon}_seed{seed}")
        args = parser.parse_args(job["args"][2:])
        relative = args.root_path[2:] if args.root_path.startswith("./") else args.root_path
        args.root_path = str(REPO / relative)
    elif dataset == "weather":
        args = parser.parse_args([])
        args.data = "custom"
        args.root_path = str(ROOT / "data")
        args.data_path = "weather.csv"
        args.model_id = f"weather_720_{horizon}"
        args.seq_len = 720
        args.pred_len = horizon
        args.enc_in = args.dec_in = args.c_out = 21
        args.learning_rate = 0.001
        args.topm = 20
        args.time_aware_weight = 0.5
        args.freq = "h"
        args.batch_size = 32
        args.train_epochs = 10
        args.num_workers = 0
        args.seed = seed
    elif dataset == "illness":
        args = parser.parse_args([])
        args.data = "custom"
        args.root_path = str(ROOT / "data" / "illness")
        args.data_path = "national_illness.csv"
        import pandas as pd
        columns = list(pd.read_csv(Path(args.root_path) / args.data_path, nrows=0).columns)
        if "date" not in columns or len(columns) < 3:
            raise ValueError("Illness CSV must contain a date column and at least two series columns.")
        args.target = next(column for column in reversed(columns) if column != "date")
        args.enc_in = args.dec_in = args.c_out = len(columns) - 1
        args.model_id = f"illness_36_{horizon}"
        args.seq_len = 36
        args.label_len = 18
        args.pred_len = horizon
        args.learning_rate = 0.001
        args.topm = 20
        args.time_aware_weight = 0.5
        args.freq = "w"
        args.features = "M"
        args.batch_size = 32
        args.train_epochs = 10
        args.num_workers = 0
        args.seed = seed
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    args.gpu = 0
    args.use_gpu = True
    if args.batch_size != 32 or args.train_epochs != 10:
        raise ValueError("The published experiment protocol expects batch size 32 and 10 epochs.")
    return args
