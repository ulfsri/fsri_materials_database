"""Plot calculated density and thermal conductivity as interactive HTML."""

from dil_data import TEMPERATURE
from thermophysical_data import CONDUCTIVITY, DENSITY, UNITS, run, series


def hover(quantity, data):
    import numpy as np

    template = "%{x} &deg;C<br>Smoothed " + quantity + ": %{y:.5g} " + UNITS[quantity]
    if quantity == DENSITY:
        detail = data[["mass", "ratio"]].copy()
        template += "<br>STA m/m0: %{customdata[0]:.5f}<br>DIL V/V0: %{customdata[1]:.5f}"
    else:
        detail = data[["rho", "alpha", "cp"]].copy()
        detail["flash"] = np.where(data["setpoint"], "setpoint", "interpolated")
        detail["source"] = np.where(data["baseline"], "includes event baseline", "measured")
        template += (
            "<br>Density: %{customdata[0]:.5g} kg/m\u00b3"
            "<br>LFA: %{customdata[1]:.5g} mm\u00b2/s (%{customdata[3]})"
            "<br>STA Cp: %{customdata[2]:.5g} J/(kg K) (%{customdata[4]})"
        )
    template += f"<br>Smoothed propagated SD: %{{customdata[{len(detail.columns)}]}}<extra>%{{fullData.name}}</extra>"
    detail["sd"] = data["sd"].map(lambda s: f"{s:.5g} {UNITS[quantity]}" if np.isfinite(s) else "unavailable")
    return detail, template


def plot(material, quantity, curves, version, target):
    import numpy as np
    import plotly.graph_objects as go
    from plotly.colors import hex_to_rgb

    fig = go.Figure()
    for curve, color, bands, isolated in series(material, quantity, curves):
        red, green, blue = hex_to_rgb(color)
        for x, lower, upper in bands:
            if len(x) == 1:
                fig.add_scatter(x=x * 2, y=lower + upper, mode="lines", line_color=color,
                                legendgroup=curve.label, showlegend=False, hoverinfo="skip")
                continue
            for bound, fill in ((lower, "none"), (upper, "tonexty")):
                fig.add_scatter(
                    x=x, y=bound, mode="lines", line_width=0, fill=fill,
                    fillcolor=f"rgba({red},{green},{blue},0.2)", legendgroup=curve.label,
                    showlegend=False, hoverinfo="skip",
                )
        data = curve.data
        detail, template = hover(quantity, data)
        setpoints = data.get("setpoint", False)
        fig.add_scatter(
            x=data.index, y=data["mean"], name=curve.label, legendgroup=curve.label,
            mode="lines+markers" if "setpoint" in data or isolated.any() else "lines", connectgaps=False,
            marker_size=np.where(setpoints, 7, np.where(isolated, 5, 0)),
            marker_symbol=np.where(setpoints, "circle", "x").tolist(),
            line_color=color, line_width=2, customdata=detail, hovertemplate=template,
        )

    title = f"{material.replace('_', ' ')} | Calculated {quantity}"
    fig.update_layout(
        title_text=title, title_font_size=18, title_x=0.03, title_y=1, title_yanchor="top", title_pad_t=32,
        xaxis_title=TEMPERATURE, yaxis_title=f"{quantity} ({UNITS[quantity]})",
        font_size=18, template="plotly_white", margin_t=86, hoverlabel_namelength=-1,
        legend_orientation="h", legend_y=-0.2, legend_font_size=14, legend_groupclick="togglegroup",
    )
    if quantity == CONDUCTIVITY:
        fig.update_yaxes(rangemode="nonnegative")
    fig.add_annotation(text=f"Repository Version: {version}", showarrow=False, font_size=14,
                       x=1, y=1, xref="paper", yref="paper", xanchor="right", yanchor="bottom")
    fig.write_html(target, include_plotlyjs="cdn")


if __name__ == "__main__":
    run(plot, "html")
