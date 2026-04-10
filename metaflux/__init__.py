# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
MetaFlux — Genome-Scale Metabolic Network Analysis Engine.

Pure Python FBA/FVA/gene-KO/synthetic-lethality/13C-MFA.
No COBRApy, no Gurobi, no GLPK.
"""

from metaflux.core import MetabolicModel
from metaflux.ecoli_core import build_ecoli_core_model
from metaflux.fba import run_fba, print_fba_summary
from metaflux.fva import run_fva
from metaflux.gene_ko import gene_deletion_screen
from metaflux.synthetic_lethality import synthetic_lethality_screen
from metaflux.mfa_13c import run_13C_MFA
from metaflux.visualization import visualize_metaflux
from metaflux.orchestrate import run_metaflux

__version__ = "0.1.0"
__all__ = [
    "MetabolicModel",
    "build_ecoli_core_model",
    "run_fba",
    "print_fba_summary",
    "run_fva",
    "gene_deletion_screen",
    "synthetic_lethality_screen",
    "run_13C_MFA",
    "visualize_metaflux",
    "run_metaflux",
]
