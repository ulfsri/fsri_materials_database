"""Reduce one HFM property at a time for the PDF and website plots."""

import re
from collections import defaultdict
from io import StringIO

import pandas as pd

from material_plots import specimen_label, specimen_suffix, write_variation_table


def heat_flow(text):
    # Some WinTherm notes spell perpendicular "perpenducular".
    match = re.search(
        r"\bheat\s+flow\s+(?:is\s+)?(parallel|perpend[iu]cular)\s+to\s+(?:both\s+)?"
        r"((?:(?:edge|face|end) )?grain|(?:plane (?:of (?:wood )?|parallel to ))?layers)\b",
        text, re.IGNORECASE,
    )
    if not match:
        return ""
    direction = "Parallel" if match[1].lower() == "parallel" else "Perpendicular"
    surface = "layers" if match[2].lower().endswith("layers") else match[2].lower()
    return f"{direction} to {surface}"


def readings(path, conductivity, html):
    # Normalize the Wintherm export in memory, not in another *.tst beside the input.
    text = path.read_text(encoding="utf-16").replace("\t\t", "\t")
    lines = text.splitlines()
    headers = [i + 2 for i, line in enumerate(lines) if "Results Table -- SI Units" in line]
    if not headers:
        print(f"Skipping {path}: no completed SI results table")
        return None
    header = headers[-1]
    options = {"sep": "\t", "header": header, "engine": "python", "skip_blank_lines": False}
    if conductivity:
        if header < len(lines) and "Spc Heat" in lines[header]:
            print(f"Skipping {path}: SI table contains specific heat, not conductivity")
            return None
        table = pd.read_csv(StringIO(text), usecols=[1, 2, 3, 4], index_col="Mean Temp", **options)
        values = table.dropna()["Average Cond"]
        values.attrs["flow"] = heat_flow(text)
        cut = re.search(r"\bcut from (?:the )?(center|outside)\b", text, re.IGNORECASE)
        values.attrs["cut"] = cut[1].lower() if cut else ""
    else:
        table = pd.read_csv(StringIO(text), skiprows=[header + 1], **options).dropna(axis=1)
        table.rename(columns={"Unnamed: 0": "Mean Temp", "Mean Temp": "Enthalpy",
                              "Enthalpy   ": "Specific Heat"}, inplace=True)
        values = table.set_index("Mean Temp")["Specific Heat"]
    if values.empty:
        raise ValueError(f"{path}: empty HFM results table")
    values.index = values.index.to_series().astype(float).round(0 if conductivity and html else 1)
    return values


def conductivity_groups(tests, material, condition):
    """Use only consistent notes from the same numbered specimen and moisture state."""
    directions = defaultdict(set)
    cuts = defaultdict(set)
    runs = []
    for path, values in tests:
        fields = specimen_suffix(path.stem, path.parent.parent.name).split("_")
        sample = next((s.upper() for s in fields if re.fullmatch(r"S\d+", s, re.IGNORECASE)), "")
        preparation = "_".join(s for s in fields if not re.fullmatch(
            r"HFM|Wet|Dry|Conductivity|[SR]\d+|\d{5,8}", s, re.IGNORECASE
        ))
        label = specimen_label(path, preparation)
        key = (label.casefold(), sample or path)
        if values.attrs["flow"]:
            directions[key].add(values.attrs["flow"])
        if values.attrs["cut"]:
            cuts[key].add(values.attrs["cut"])
        runs.append((label, key, values))

    for (_, sample), locations in cuts.items():
        if len(locations) > 1:
            print(f"WARNING: {material} {condition}: conflicting cut locations for {sample}; keeping specimen separate")

    groups = defaultdict(list)
    labels = {}
    for label, key, values in runs:
        flow = next(iter(directions[key])) if len(directions[key]) == 1 else values.attrs["flow"]
        cut = next(iter(cuts[key]), "") if len(cuts[key]) < 2 else key[1]
        # A filename's "Perpendicular" alone cannot distinguish edge from face grain.
        direction, _, rest = label.partition(", ")
        if flow.startswith(direction + " to "):
            label = rest
        label = ", ".join(filter(None, (flow, label, cut)))
        groups[labels.setdefault(label.casefold(), label)].append(values)
    return groups


def summarize(job, *, html):
    conductivity = job.variant == "conductivity"
    runs = {"Wet": {}, "Dry": {}}
    densities = {"Wet": [], "Dry": []}
    for path in job.paths:
        fields = path.stem.lower().split("_")
        if "dry" not in fields and "wet" not in fields:
            print(f"Skipping {path}: missing Wet or Dry condition")
            continue
        condition = "Dry" if "dry" in fields else "Wet"
        if conductivity:
            condition = next(field.title() for field in reversed(fields) if field in {"wet", "dry"})
        if path.suffix.lower() == ".csv":
            density = pd.read_csv(path, index_col=0).iloc[:, 0]
            densities[condition].append(density["Sample Density [kg/m3]"])
        else:
            values = readings(path, conductivity, html)
            if values is not None:
                # Keep the last dated export for each specimen and replicate.
                identity = re.sub(r"_\d{6}_(R\d+)$", r"_\1", path.stem, flags=re.IGNORECASE)
                runs[condition][identity.casefold() if conductivity else identity] = (path, values)

    summary = pd.DataFrame()
    for condition, tests in runs.items():
        if not tests:
            continue
        if not conductivity and not densities[condition]:
            print(f"Skipping {job.material} {condition} specific heat: missing density")
            continue
        divisor = 1 if conductivity else pd.Series(densities[condition]).mean()
        if conductivity:
            variants = conductivity_groups(tests.values(), job.material, condition)
        else:
            variants = {"": [values for _, values in tests.values()]}
        for variant in sorted(variants, key=str.casefold):
            replicates = variants[variant]
            label = variant or (job.material.replace("_", " ") if len(variants) > 1 else "")
            name = f"{condition}, {label}" if label else condition
            groups = pd.concat(replicates).groupby(level=0)
            temperatures = groups.groups if conductivity else replicates[0].index.unique()
            for temperature in temperatures:
                samples = groups.get_group(temperature)
                mean, sd = samples.mean() / divisor, samples.std() / divisor
                if html:
                    digits = 3 if conductivity else 0
                    mean, sd = round(mean, digits), round(sd, digits)
                summary.at[temperature, f"{name}_mean"] = mean
                summary.at[temperature, f"{name}_std"] = sd
    return summary


def series(summary):
    colors = {"Wet": ("blue", "green", "purple", "teal", "navy"),
              "Dry": ("red", "orange", "brown", "magenta", "maroon")}
    indices = defaultdict(int)
    for column in summary:
        if not column.endswith("_mean"):
            continue
        label = column.removesuffix("_mean")
        state = label.partition(", ")[0]
        palette = colors[state]
        color = palette[indices[state] % len(palette)]
        indices[state] += 1
        mean = summary[column].dropna().sort_index()
        yield label, color, mean, summary.loc[mean.index, f"{label}_std"]


def write_conductivity_table(summary, target):
    groups = {}
    for label, _, mean, sd in series(summary):
        groups[label] = pd.DataFrame({
            "Conductivity Mean (W/m-K)": mean.map("{:.3f}".format),
            "Standard Deviation (W/m-K)": sd.map("{:.3f}".format, na_action="ignore").fillna("N/A"),
        })
    write_variation_table(groups, target)
