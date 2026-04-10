# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
Core data structures for MetaFlux.
"""

from dataclasses import dataclass, field
import re


@dataclass
class MetabolicModel:
    """
    Genome-scale metabolic network model.

    Attributes:
        S:   (n_metabolites × n_reactions) stoichiometric matrix
             S[i,j] > 0: metabolite i is produced by reaction j
             S[i,j] < 0: metabolite i is consumed by reaction j
        lb:  (n_reactions,) lower bounds (negative = reversible)
        ub:  (n_reactions,) upper bounds
        c:   (n_reactions,) objective coefficients (1 at biomass, 0 elsewhere)
        metabolites: metabolite ID list
        reactions:   reaction ID list
        genes:       gene ID list
        gpr:         {reaction_id: boolean GPR rule string}
        reaction_names: {reaction_id: human-readable name}
        subsystems:   {reaction_id: pathway name}
    """
    S: object
    lb: object
    ub: object
    c: object
    metabolites: list
    reactions: list
    genes: list = field(default_factory=list)
    gpr: dict = field(default_factory=dict)
    reaction_names: dict = field(default_factory=dict)
    metabolite_names: dict = field(default_factory=dict)
    subsystems: dict = field(default_factory=dict)

    @property
    def n_metabolites(self) -> int:
        return len(self.metabolites)

    @property
    def n_reactions(self) -> int:
        return len(self.reactions)

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    def reaction_idx(self, rxn_id: str) -> int:
        return self.reactions.index(rxn_id)

    def metabolite_idx(self, met_id: str) -> int:
        return self.metabolites.index(met_id)

    def set_bounds(self, rxn_id: str, lb: float, ub: float):
        idx = self.reaction_idx(rxn_id)
        self.lb[idx] = lb
        self.ub[idx] = ub

    def knockout_gene(self, gene_id: str) -> "MetabolicModel":
        """
        Return new model with gene_id knocked out.
        Uses GPR rules to determine affected reactions.
        """
        model = self.copy()
        for rxn_id, gpr_rule in self.gpr.items():
            if gene_id not in gpr_rule:
                continue
            try:
                ko_result = _evaluate_gpr(gpr_rule, {gene_id: False})
                if not ko_result:
                    idx = model.reactions.index(rxn_id)
                    model.lb[idx] = 0.0
                    model.ub[idx] = 0.0
            except Exception:
                idx = model.reactions.index(rxn_id)
                model.lb[idx] = 0.0
                model.ub[idx] = 0.0
        return model

    def copy(self) -> "MetabolicModel":
        import numpy as np
        return MetabolicModel(
            S=self.S.copy(), lb=self.lb.copy(), ub=self.ub.copy(), c=self.c.copy(),
            metabolites=list(self.metabolites), reactions=list(self.reactions),
            genes=list(self.genes), gpr=dict(self.gpr),
            reaction_names=dict(self.reaction_names),
            metabolite_names=dict(self.metabolite_names),
            subsystems=dict(self.subsystems)
        )


def _evaluate_gpr(gpr_rule: str, gene_states: dict) -> bool:
    """
    Evaluate a Boolean GPR rule with a dictionary of gene states.
    Rule syntax: "gene1 and gene2", "gene1 or gene2", "(gene1 or gene2) and gene3"
    Default state for unspecified genes is True (active).
    """
    if not gpr_rule.strip():
        return True
    expr = gpr_rule
    for gene, state in gene_states.items():
        expr = expr.replace(gene, str(state))
    expr = re.sub(r'\b[A-Za-z][A-Za-z0-9_]*\b', 'True', expr)
    try:
        return bool(eval(expr))
    except Exception:
        return True
