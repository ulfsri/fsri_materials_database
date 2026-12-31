"""Plot LFA thermal diffusivity as one PDF per material."""

from lfa_data import DIFFUSIVITY, bands, run, series


def plot(material, tests, caption, version, target):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6))
    ax = fig.add_axes([0.15, 0.3, 0.77, 0.65])
    for label, color, temperatures, means, sd in series(tests, material):
        ax.plot(temperatures, means, color=color, linewidth=2, marker="o", label=label)
        for x, lower, upper in bands(temperatures, means, sd):
            if len(x) == 1:
                ax.vlines(x, lower, upper, color=color)
            else:
                ax.fill_between(x, lower, upper, color=color, alpha=0.2)

    ax.set_xlabel("Temperature (C)", fontsize=20)
    ax.set_ylabel(DIFFUSIVITY, fontsize=20)
    ax.tick_params(labelsize=18, length=8, width=0.75, direction="inout")
    top = ax.secondary_xaxis("top")
    top.set_xticks(ax.get_xticks())
    top.tick_params(direction="in", length=4, labeltop=False)
    right = ax.secondary_yaxis("right")
    right.set_yticks(ax.get_yticks())
    right.tick_params(direction="in", length=4, labelright=False)
    ax.text(0, 1, caption, ha="left", va="bottom", transform=ax.transAxes)
    ax.text(1, 1, f"Repository Version: {version}", ha="right", va="bottom", transform=ax.transAxes)

    compact = len(ax.lines) > 4
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19 if compact else -0.23),
              fontsize=12 if compact else 16, ncols=2, frameon=True, framealpha=1)
    fig.savefig(target, metadata={"Title": f"{material.replace('_', ' ')} - Thermal Diffusivity"})


if __name__ == "__main__":
    run(plot, "pdf")
