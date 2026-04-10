# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
5-panel visualization for MetaFlux analysis results.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots


SUBSYS_COLORS = {
    "Glycolysis": "#e74c3c", "TCA": "#3498db", "PPP": "#2ecc71",
    "OxPhos": "#f39c12", "Fermentation": "#9b59b6",
    "Transport": "#95a5a6", "Anaplerosis": "#1abc9c",
    "Exchange": "#bdc3c7", "Maintenance": "#e67e22",
    "Biomass": "#2c3e50", "Cofactor": "#16a085",
}


def visualize_metaflux(
    model,
    fba_result: dict,
    fva_df,
    ko_df,
    mfa_result: dict = None,
    output_path: str = "metaflux.html"
):
    """
    Generate a 5-panel metabolic analysis visualization.

    Panels:
      1. Flux distribution by metabolic subsystem (bar)
      2. FVA ranges — top 20 most variable reactions (box)
      3. Single-gene KO growth effects (scatter)
      4. 13C labeling: measured vs predicted (scatter + fit line)
      5. Reaction type summary (essential/blocked/variable) + model table
    """
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Flux Distribution by Subsystem",
            "FVA Ranges (Top 20 Variable Reactions)",
            "Single-Gene KO Growth Effects",
            "13C Labeling: Measured vs Predicted",
            "Reaction Types",
            "Model Summary",
        ],
        specs=[
            [{"type": "bar"}, {"type": "box"}],
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "bar"}, {"type": "table"}],
        ],
        vertical_spacing=0.12, horizontal_spacing=0.10
    )

    fluxes = fba_result.get("fluxes", {})

    # ── Panel 1: Flux by subsystem ────────────────────────────────────
    by_subsys = {}
    for rxn, flux in fluxes.items():
        if abs(flux) < 1e-6:
            continue
        subsys = model.subsystems.get(rxn, "Other")
        by_subsys.setdefault(subsys, []).append(abs(flux))

    for subsys, vals in sorted(by_subsys.items()):
        fig.add_trace(go.Bar(
            name=subsys, x=[subsys], y=[sum(vals)],
            marker_color=SUBSYS_COLORS.get(subsys, "#7f8c8d"),
            hovertemplate=f"{subsys}: {{y:.2f}} total flux<extra></extra>"
        ), row=1, col=1)

    # ── Panel 2: FVA ranges ───────────────────────────────────────────
    if len(fva_df) > 0:
        top_fva = fva_df.dropna().sort_values("range", ascending=False).head(20)
        for _, row in top_fva.iterrows():
            subsys = model.subsystems.get(row["reaction"], "Other")
            fig.add_trace(go.Box(
                y=[row["min_flux"], row["max_flux"]],
                name=str(row["reaction"])[:14],
                marker_color=SUBSYS_COLORS.get(subsys, "#7f8c8d"),
                showlegend=False, boxmean=False,
                hovertext=f"range={row['range']:.3f}"
            ), row=1, col=2)

    # ── Panel 3: Gene KO effects ──────────────────────────────────────
    if len(ko_df) > 0:
        color_map = {"lethal": "#e74c3c", "reduced": "#f39c12", "neutral": "#2ecc71"}
        for cls, grp in ko_df.groupby("classification"):
            fig.add_trace(go.Scatter(
                x=list(range(len(grp))), y=grp["growth_ratio"],
                mode="markers",
                marker=dict(size=8, color=color_map.get(cls, "#95a5a6"), opacity=0.7),
                name=cls,
                text=grp["gene"],
                hovertemplate="%{text}: %{y:.3f}× WT<extra></extra>"
            ), row=2, col=1)
        fig.add_hline(y=0.01, line_dash="dash", line_color="red",
                      annotation_text="Lethality threshold", row=2, col=1)

    # ── Panel 4: 13C labeling fit ─────────────────────────────────────
    if mfa_result and mfa_result.get("status") == "optimal":
        mets = list(mfa_result["measured_labeling"].keys())
        measured = [mfa_result["measured_labeling"][m] for m in mets]
        predicted = [mfa_result["predicted_labeling"].get(m, 0) for m in mets]

        fig.add_trace(go.Scatter(
            x=measured, y=predicted,
            mode="markers+text",
            text=mets, textposition="top right",
            marker=dict(size=10, color="#3498db"),
            name="13C fit"
        ), row=2, col=2)
        lim = max(max(measured or [0]), max(predicted or [0])) + 0.05
        fig.add_trace(go.Scatter(
            x=[0, lim], y=[0, lim], mode="lines",
            line=dict(dash="dash", color="gray"),
            name="Perfect fit", showlegend=False
        ), row=2, col=2)

    # ── Panel 5: Essential vs blocked ──────────────────────────────────
    if len(fva_df) > 0:
        counts = fva_df[["essential", "blocked"]].sum()
        variable = len(fva_df) - counts["essential"] - counts["blocked"]
        fig.add_trace(go.Bar(
            x=["Essential", "Variable", "Blocked"],
            y=[int(counts["essential"]), int(variable), int(counts["blocked"])],
            marker_color=["#e74c3c", "#2ecc71", "#95a5a6"],
            name="Reaction types"
        ), row=3, col=1)

    # ── Panel 6: Summary table ─────────────────────────────────────────
    ko_lethal = (ko_df[ko_df["classification"] == "lethal"]["gene"].tolist()[:5]
                 if len(ko_df) > 0 else [])
    table_data = [
        ["Metabolites", "Reactions", "Genes",
         "WT Growth (h⁻¹)", "Essential Rxns", "Essential Genes"],
        [
            str(model.n_metabolites), str(model.n_reactions), str(model.n_genes),
            f"{fba_result['objective']:.4f}",
            str(int(fva_df["essential"].sum())) if len(fva_df) > 0 else "N/A",
            ", ".join(ko_lethal[:3]) if ko_lethal else "N/A"
        ]
    ]
    fig.add_trace(go.Table(
        header=dict(
            values=table_data[0],
            fill_color="#2c3e50",
            font=dict(color="white", size=11)
        ),
        cells=dict(
            values=[[v] for v in table_data[1]],
            fill_color="#ecf0f1", font=dict(size=11), height=30
        )
    ), row=3, col=2)

    fig.update_layout(
        title=dict(
            text=(
                f"<b>MetaFlux: Metabolic Network Analysis</b><br>"
                f"<sub>{model.n_metabolites} metabolites | {model.n_reactions} reactions"
                f" | FBA + FVA + KO + 13C MFA</sub>"
            ),
            x=0.5, font=dict(size=15)
        ),
        height=1100, template="plotly_white",
        paper_bgcolor="#fafafa", showlegend=True,
        legend=dict(orientation="h", y=-0.05)
    )

    fig.write_html(output_path)
    print(f"Visualization saved: {output_path}")
    return fig
