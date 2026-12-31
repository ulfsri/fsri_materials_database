"""Plot dilatometry relative length change (dL/L0) as interactive HTML."""

from dil_data import STRAIN, TEMPERATURE, run, series


def plot(material, results, caption, version, target):
    import plotly.graph_objects as go
    from plotly.colors import hex_to_rgb

    fig = go.Figure()
    for label, color, mean, lower, upper, count in series(results):
        if lower.notna().any():
            red, green, blue = hex_to_rgb(color)
            for bound, fill in ((lower, "none"), (upper, "tonexty")):
                fig.add_scatter(
                    x=mean.index, y=bound, mode="lines", line_width=0, fill=fill,
                    fillcolor=f"rgba({red},{green},{blue},0.2)", legendgroup=label,
                    showlegend=False, hoverinfo="skip",
                )
        fig.add_scatter(
            x=mean.index, y=mean, name=label, legendgroup=label, mode="lines",
            line_color=color, line_width=2, customdata=count,
            hovertemplate=(
                "%{x} &deg;C<br>Mean dL/L0: %{y:.5g}"
                "<br>Replicates: %{customdata}<extra>%{fullData.name}</extra>"
            ),
        )
    fig.update_layout(
        title=(f"{material.replace('_', ' ')} | Relative Length Change"
               f"<br><sup>{caption}  |  Replicate mean \u00b1 2 SD where available</sup>"),
        xaxis_title=TEMPERATURE, yaxis_title=STRAIN, font_size=18, template="plotly_white",
        legend_orientation="h", legend_y=-0.2, legend_font_size=14, margin_t=120, hoverlabel_namelength=-1,
    )
    fig.add_annotation(text=f"Repository Version: {version}", showarrow=False, font_size=14,
                       x=1, y=1, xref="paper", yref="paper", xanchor="right", yanchor="bottom")
    fig.write_html(target, include_plotlyjs="cdn")


if __name__ == "__main__":
    run(plot, "html")
