from metaflux import build_ecoli_core_model, run_fba
import numpy as np

model = build_ecoli_core_model()
fba = run_fba(model)
print(f"Status: {fba['status']}, Objective: {fba['objective']}")

# Check active reactions with nonzero flux
fluxes = fba["fluxes"]
active = {r: v for r, v in fluxes.items() if abs(v) > 1e-6}
print(f"\nActive reactions ({len(active)}):")
for r, v in sorted(active.items(), key=lambda x: abs(x[1]), reverse=True)[:20]:
    print(f"  {r}: {v:.4f}")

# Check NADH16 specifically - is it active?
nadh16_flux = fluxes.get("NADH16", 0)
print(f"\nNADH16 flux: {nadh16_flux}")

# Check if biomass is consuming/producing atp
j_bm = model.reactions.index("BIOMASS_Ecoli_core_w_GAM")
print(f"\nBiomass atp_c coefficient: {model.S[model.metabolites.index('atp_c'), j_bm]:.4f}")

# Check atp_c mass balance
j_atp = model.metabolites.index('atp_c')
print(f"\natp_c column (all reactions producing/consuming ATP):")
for j, rxn in enumerate(model.reactions):
    coeff = model.S[j_atp, j]
    if coeff != 0:
        print(f"  {rxn}: {coeff:.4f}  (flux={fluxes.get(rxn,0):.4f})")

# Check if there's a proton cycling issue
j_h = model.metabolites.index('h_c')
print(f"\nh_c column (proton cycling):")
for j, rxn in enumerate(model.reactions):
    coeff = model.S[j_h, j]
    if coeff != 0:
        print(f"  {rxn}: {coeff:.4f}  (flux={fluxes.get(rxn,0):.4f})")

# Check NADH production/consumption
j_nadh = model.metabolites.index('nadh_c')
print(f"\nnadh_c column:")
for j, rxn in enumerate(model.reactions):
    coeff = model.S[j_nadh, j]
    if coeff != 0:
        print(f"  {rxn}: {coeff:.4f}  (flux={fluxes.get(rxn,0):.4f})")
