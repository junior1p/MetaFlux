# MetaFlux

**Genome-Scale Metabolic Network Analysis Engine**

Pure Python FBA/FVA/gene-KO/synthetic-lethality/13C-MFA — no COBRApy, no Gurobi, no GLPK.

```
pip install numpy scipy pandas plotly
```

```python
from metaflux import build_ecoli_core_model, run_fba, run_fva

model = build_ecoli_core_model()
result = run_fba(model)
print(f"WT growth: {result['objective']:.4f} h⁻¹")

fva_df = run_fva(model)
print(f"Essential reactions: {fva_df['essential'].sum()}")
```

## Modules

| Module | Description |
|--------|-------------|
| `fba` | Flux Balance Analysis via scipy HiGHS |
| `fva` | Flux Variability Analysis |
| `gene_ko` | Single-gene deletion screen |
| `synthetic_lethality` | Pairwise double-KO screen |
| `mfa_13c` | 13C Metabolic Flux Analysis |
| `visualization` | 5-panel Plotly interactive figures |
| `ecoli_core` | Built-in E. coli core model (95 rxns, 72 mets) |

## License

Apache 2.0
