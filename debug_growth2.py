"""Debug growth rate - compare COBRApy vs our FBA fluxes."""
import numpy as np
import cobra
import sys
sys.path.insert(0, '/root/MetaFlux')
from metaflux.ecoli_core import build_ecoli_core_model
from metaflux.fba import run_fba

cobra_model = cobra.io.load_model("textbook")
cobra_sol = cobra_model.optimize()
print(f"COBRApy growth: {cobra_sol.objective_value:.4f}")
cobra_fluxes = cobra_sol.fluxes

our_model = build_ecoli_core_model()
our_fba = run_fba(our_model)
print(f"Our growth: {our_fba['objective']:.4f}")

# Compare key fluxes
print("\n--- Key reaction fluxes ---")
for rxn_id in ["Biomass_Ecoli_core", "ATPS4r", "NADH16", "EX_glc__D_e",
               "PDH", "CS", "ICDHyr", "AKGDH", "SUCDi", "FUM", "MDH",
               "PFK", "PYK", "PGI", "G6PDH2r", "GND", "PPC", "ME1",
               "LDH_D", "PFL", "ALCD2x", "ACKr"]:
    c_flux = cobra_fluxes[rxn_id] if rxn_id in cobra_fluxes.index else 0
    o_flux = our_fba['fluxes'].get(rxn_id, 0)
    if abs(c_flux - o_flux) > 0.01:
        print(f"  {rxn_id}: COBRApy={c_flux:.3f}, ours={o_flux:.3f}  *** DIFF ***")
    else:
        print(f"  {rxn_id}: COBRApy={c_flux:.3f}, ours={o_flux:.3f}")

# Now check which metabolites are different
print("\n--- Metabolite counts ---")
cobra_mets = set(m.id for m in cobra_model.metabolites)
our_mets = set(our_model.metabolites)
print(f"COBRApy: {len(cobra_mets)} metabolites")
print(f"Ours: {len(our_mets)} metabolites")
print(f"Missing: {cobra_mets - our_mets}")
print(f"Extra: {our_mets - cobra_mets}")

# Reaction count
cobra_rxns = set(r.id for r in cobra_model.reactions)
our_rxns = set(our_model.reactions)
print(f"\nCOBRApy: {len(cobra_rxns)} reactions")
print(f"Ours: {len(our_rxns)} reactions")
print(f"Missing: {cobra_rxns - our_rxns}")
print(f"Extra: {our_rxns - cobra_rxns}")

# Compare our model S rank
print(f"\nCOBRApy S rank: {np.linalg.matrix_rank(cobra.util.create_stoichiometric_matrix(cobra_model, array_type='dense'))}")
print(f"Our S rank: {np.linalg.matrix_rank(our_model.S)}")
