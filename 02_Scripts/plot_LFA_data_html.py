"""Create one interactive LFA graph and one thermal diffusivity table per material."""

from decimal import ROUND_HALF_UP, Decimal

from lfa_data import DIFFUSIVITY, bands, run, series
from material_plots import TEMPERATURE


def format_diffusivity(mean: float, sd: float | None) -> tuple[str, str | None]:
    if sd is None or sd == 0:
        return f"{mean:.5g}", None if sd is None else "0"

    spread = Decimal(str(sd))
    place = Decimal(1).scaleb(spread.adjusted())
    # A carry changes the reporting place: 0.0098 becomes 0.01, not 0.010.
    spread = spread.quantize(place, rounding=ROUND_HALF_UP).normalize()
    center = Decimal(str(mean)).quantize(spread, rounding=ROUND_HALF_UP)
    return str(center), str(spread)


def plot(material, tests, caption, version, target):
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.colors import hex_to_rgb

    fig = go.Figure()
    rows = []
    for label, color, temperatures, means, sd in series(tests, material):
        hover = []
        for t, m, s in zip(temperatures, means, sd):
            center, spread = format_diffusivity(m, s)
            rows.append((label, t, center, "N/A" if spread is None else spread))
            hover.append((center, "unavailable (one replicate)" if spread is None else f"{spread} mm\u00b2/s"))
        red, green, blue = hex_to_rgb(color)
        for x, lower, upper in bands(temperatures, means, sd):
            if len(x) == 1:
                fig.add_scatter(x=x * 2, y=lower + upper, mode="lines", line_color=color,
                                legendgroup=label, showlegend=False, hoverinfo="skip")
                continue
            for bound, fill in ((lower, "none"), (upper, "tonexty")):
                fig.add_scatter(
                    x=x, y=bound, mode="lines", line_width=0, fill=fill,
                    fillcolor=f"rgba({red},{green},{blue},0.2)", legendgroup=label,
                    showlegend=False, hoverinfo="skip",
                )
        fig.add_scatter(
            x=temperatures, y=means, mode="lines+markers", name=label, legendgroup=label,
            line_color=color, line_width=2, marker_size=8,
            customdata=hover,
            hovertemplate=(
                "Setpoint: %{x} &deg;C<br>Mean diffusivity: %{customdata[0]} mm\u00b2/s"
                "<br>Replicate SD: %{customdata[1]}<extra>%{fullData.name}</extra>"
            ),
        )
    fig.update_layout(
        xaxis_title="Temperature (&deg;C)", yaxis_title=DIFFUSIVITY, font_size=18,
        template="plotly", margin={"l": 25, "r": 25, "b": 40, "t": 40, "pad": 4},
    )
    fig.add_annotation(text=caption, showarrow=False, font_size=12, font_color="black",
                       x=0, y=1, yshift=22, xref="paper", yref="paper", xanchor="left", yanchor="bottom")
    fig.add_annotation(text=f"Repository Version: {version}", showarrow=False, font_size=15,
                       font_color="black", x=1, y=1.02, xref="paper", yref="paper", xanchor="right")
    fig.write_html(target, include_plotlyjs="cdn")
    return pd.DataFrame(rows, columns=[
        "Condition", TEMPERATURE, f"Mean {DIFFUSIVITY}", "Replicate SD (mm\u00b2/s)",
    ])


if __name__ == "__main__":
    run(plot, "html")
