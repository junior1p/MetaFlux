from metaflux import build_ecoli_core_model, run_fba, run_fva

model = build_ecoli_core_model()
fba = run_fba(model)
print(f"WT growth: {fba['objective']:.4f} h^-1")

fva = run_fva(model, fraction_of_optimum=1.0)
print(f"Essential reactions: {fva['essential'].sum()}")
print(f"Blocked reactions: {fva['blocked'].sum()}")
print("All modules OK")
