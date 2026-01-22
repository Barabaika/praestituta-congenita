from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..types import BenchmarkContext
from .base import Metric, MetricResult


def _mmseqs_available() -> bool:
    return shutil.which("mmseqs") is not None


def _write_fasta(path: str, sequences: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for i, seq in enumerate(sequences):
            f.write(f">seq_{i}\n{seq}\n")


def _count_clusters_mmseqs(
    sequences: list[str],
    *,
    s_ident: float,
    coverage: float,
    cov_mode: int,
    cluster_mode: int,
) -> int:
    if not sequences:
        raise ValueError("No sequences provided")

    with tempfile.TemporaryDirectory(prefix="cd095_") as td:
        fasta_path = os.path.join(td, "dataset.fasta")
        set_prefix = os.path.join(td, "set")
        tmp_work = os.path.join(td, "tmp")
        _write_fasta(fasta_path, sequences)

        cmd = [
            "mmseqs",
            "easy-cluster",
            fasta_path,
            set_prefix,
            tmp_work,
            "--min-seq-id",
            str(s_ident),
            "-c",
            str(coverage),
            "--cov-mode",
            str(cov_mode),
            "--cluster-mode",
            str(cluster_mode),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        clusters_tsv = f"{set_prefix}_cluster.tsv"
        df = pd.read_table(clusters_tsv, header=None)
        return int(df[0].nunique())


class CD095Metric(Metric):
    """
    CD@0.95 metric: number of clusters when clustering each sample_id's generated sequences
    using mmseqs easy-cluster at 0.95 identity.

    Adds column: cd095_n_clusters (same value repeated for all rows of a sample_id).
    """

    name = "cd095"

    def __init__(
        self,
        *,
        num_samples: int = 512,
        coverage: float = 0.8,
        cov_mode: int = 0,
        cluster_mode: int = 1,
        seq_col: str = "gen_seq",
        seed: int = 0,
    ):
        self.num_samples = int(num_samples)
        self.coverage = float(coverage)
        self.cov_mode = int(cov_mode)
        self.cluster_mode = int(cluster_mode)
        self.seq_col = str(seq_col)
        self.seed = int(seed)

    def apply(self, df: pd.DataFrame, ctx: BenchmarkContext) -> MetricResult:
        df["cd095_n_clusters"] = None

        if self.seq_col not in df.columns:
            return MetricResult(
                added_columns=["cd095_n_clusters"],
                notes={"mmseqs_available": False, "error": f"missing seq_col {self.seq_col!r}"},
            )

        if not _mmseqs_available():
            return MetricResult(added_columns=["cd095_n_clusters"], notes={"mmseqs_available": False})

        rng = np.random.default_rng(seed=self.seed)
        per_sample: Dict[int, Optional[int]] = {}

        for sid, g in tqdm(df.groupby("sample_id", sort=False)):
            try:
                sid_i = int(sid)
            except Exception:
                continue

            seqs_all = [s for s in g[self.seq_col].tolist() if isinstance(s, str) and s]
            if not seqs_all:
                per_sample[sid_i] = None
                continue

            k = min(self.num_samples, len(seqs_all))
            idx = rng.permutation(len(seqs_all))[:k]
            subset = [seqs_all[i] for i in idx]

            try:
                per_sample[sid_i] = _count_clusters_mmseqs(
                    subset,
                    s_ident=0.95,
                    coverage=self.coverage,
                    cov_mode=self.cov_mode,
                    cluster_mode=self.cluster_mode,
                )
            except Exception:
                per_sample[sid_i] = None

        df["cd095_n_clusters"] = df["sample_id"].map(lambda x: per_sample.get(int(x), None))
        n_scored = sum(v is not None for v in per_sample.values())
        return MetricResult(
            added_columns=["cd095_n_clusters"],
            notes={"mmseqs_available": True, "n_samples_scored": int(n_scored)},
        )


