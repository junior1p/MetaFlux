"""Toy model to verify FBA solver correctness."""
import numpy as np
from metaflux.core import MetabolicModel
from metaflux.fba import run_fba

# Toy model: 2 metabolites, 3 reactions
# A -> B (v1), B -> C (v2), Biomass: A + 0.5 B -> biomass (v3)
# S = [[-1, 0, -1],   (A: v1 consumes A, v3 consumes A)
#      [ 1,-1, -0.5], (B: v1 produces B, v2 consumes B, v3 consumes B)
#      [ 0, 1,  1]]   (C: v2 produces C, v3 produces biomass)

S = np.array([
    [-1,  0, -1.0],
    [ 1, -1, -0.5],
    [ 0,  1,  1.0],
])
metabolites = ["A", "B", "C"]
reactions = ["v1", "v2", "biomass"]
lb = np.array([0.0, 0.0, 0.0])
ub = np.array([10.0, 10.0, 10.0])
c = np.array([0.0, 0.0, 1.0])  # maximize biomass

model = MetabolicModel(S=S, lb=lb, ub=ub, c=c,
                       metabolites=metabolites, reactions=reactions)

result = run_fba(model)
print(f"Toy model FBA: status={result['status']}, objective={result['objective']:.4f}")
for r, v in result['fluxes'].items():
    print(f"  {r}: {v:.4f}")

# Expected: biomass=10, v1=10, v2=5
# A balance: -v1 - biomass = 0 => v1 = biomass
# B balance: v1 - v2 - 0.5*biomass = 0 => v1 = v2 + 0.5*biomass
# With v1=10, biomass=10 => v2 = 10 - 5 = 5
# C balance: v2 + biomass = 0? Wait, C has production from v2 AND biomass? That can't be right.
# Let me fix: biomass should produce C? No, biomass is the objective, it shouldn't produce A,B,C
# Actually biomass doesn't produce or consume C
