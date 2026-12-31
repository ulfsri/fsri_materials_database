"""Plot dilatometry relative length change (dL/L0) as one PDF per material."""

from dil_data import STRAIN, TEMPERATURE, run, series


def plot(material, results, caption, version, target):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6), layout="constrained")
    ax = fig.subplots()
    for label, color, mean, lower, upper, _ in series(results):
        ax.plot(mean.index, mean, color=color, linewidth=2, label=label)
        ax.fill_between(mean.index, lower, upper, color=color, alpha=0.2)

    fig.suptitle(f"{material.replace('_', ' ')} | Relative Length Change", fontsize=18)
    ax.set_title(f"{caption}  |  Replicate mean \u00b1 2 SD where available", loc="left", fontsize=10)
    ax.set_title(f"Repository Version: {version}", loc="right", fontsize=10)
    ax.set_xlabel(TEMPERATURE, fontsize=20)
    ax.set_ylabel(STRAIN, fontsize=20)
    ax.tick_params(labelsize=16, length=8, width=0.75, direction="inout", top=True, right=True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2,
              fontsize=10 if max(map(len, results)) > 36 else 13)
    fig.savefig(target)


if __name__ == "__main__":
    run(plot, "pdf")
