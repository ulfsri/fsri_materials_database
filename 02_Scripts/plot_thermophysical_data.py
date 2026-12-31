"""Plot calculated density and thermal conductivity as separate PDFs."""

from dil_data import TEMPERATURE
from thermophysical_data import CONDUCTIVITY, UNITS, run, series


def plot(material, quantity, curves, version, target):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09, h_pad=0.11)
    ax = fig.subplots()
    for curve, color, bands, isolated in series(material, quantity, curves):
        data = curve.data
        if "setpoint" in data:
            isolated &= ~data["setpoint"]
            ax.scatter(data.index[data["setpoint"]], data.loc[data["setpoint"], "mean"], s=24, color=color)
        if isolated.any():
            ax.scatter(data.index[isolated], data.loc[isolated, "mean"], marker="x", s=18, color=color)
        ax.plot(data.index, data["mean"], color=color, linewidth=2, label=curve.label)
        for x, lower, upper in bands:
            if len(x) == 1:
                ax.vlines(x, lower, upper, color=color)
            else:
                ax.fill_between(x, lower, upper, color=color, alpha=0.2)

    title = f"{material.replace('_', ' ')} | Calculated {quantity}"
    fig.suptitle(title, fontsize=18)
    ax.set_title(f"Repository Version: {version}", loc="right", fontsize=10)
    ax.set_xlabel(TEMPERATURE, fontsize=20)
    ax.set_ylabel(f"{quantity} ({UNITS[quantity]})", fontsize=18)
    if quantity == CONDUCTIVITY and ax.get_ylim()[0] < 0:
        ax.set_ylim(bottom=0)
    ax.locator_params(axis="y", nbins=7)
    ax.tick_params(labelsize=16, length=8, width=0.75, direction="inout", top=True, right=True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=13)
    fig.savefig(target, metadata={"Title": title})


if __name__ == "__main__":
    run(plot, "pdf")
