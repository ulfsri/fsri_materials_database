"""Read DIL heating ramps and summarize relative length change (dL/L0)."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from material_plots import (
    csv_files,
    materials,
    plot_options,
    source_warning,
    specimen_label,
    specimen_suffix,
    website_output,
    write_variation_table,
)

TEMPERATURE = "Temperature (\u00b0C)"
STRAIN = "dL/L0 (dimensionless)"
SOFTENING_MATERIALS = {
    "ABS", "Black_PMMA", "Corian", "Corian_Countertop", "HDPE", "HIPS", "LDPE",
    "Nylon", "PC", "PET", "PETG", "PMMA", "Polycarbonate", "PP", "PVC",
}
COLORS = ("#008000", "#0000ff", "#ff0000", "#800080", "#ffa500", "#008080")


def read_export(path: Path):
    import numpy as np

    converted = path.parent.name.endswith("K_min")
    with path.open(encoding="utf-8-sig" if converted else "cp1252", newline="") as stream:
        reader = csv.reader(stream)
        length = ""
        remark = ""
        for row in reader:
            if not row:
                continue
            if row[0].strip() == "#SAMPLE LENGTH /mm:" and len(row) > 1:
                length = row[1].strip()
            if row[0].strip().rstrip(":") == "#REMARK":
                remark = ",".join(row[1:])
            if row[0].startswith("##"):
                header = next(reader, []) if row == ["##"] else row
                break
        else:
            raise ValueError(f"{path}: missing DIL table")
        try:
            temp = header.index("Temperature (deg C)" if converted else "##Temp./\u00b0C")
            divisor = 1.0
            if "dL/um" in header:
                length_mm = float(length) if length else 0
                if not np.isfinite(length_mm) or length_mm <= 0:
                    raise ValueError("missing or invalid initial sample length")
                divisor = 1000 * length_mm
                ratio = header.index("dL/um")
            elif "(dL/Lo)/%" in header:
                divisor = 100.0
                ratio = header.index("(dL/Lo)/%")
            else:
                ratio = header.index("dL/L0 (unitless)" if converted else "dL/Lo")
            values = [(float(row[temp]), float(row[ratio]) / divisor) for row in reader if row]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{path}:{reader.line_num}: invalid DIL table: {exc}") from exc

    if not values or not np.isfinite(values).all():
        raise ValueError(f"{path}: missing or non-finite DIL measurements")
    temperature, strain = np.asarray(values).T
    if not np.allclose(np.diff(temperature), 1.0) or np.any(strain <= -1):
        raise ValueError(f"{path}: expected a 1 degree heating ramp and positive specimen lengths")
    return temperature, strain, remark


def read_ramp(path: Path):
    temperature, strain, _ = read_export(path)
    return temperature, strain


def strain_curve(temperature, strain, truncate):
    """Interpolate measured dL/L0 only within the replicate's temperature range."""
    import numpy as np
    import pandas as pd

    if truncate:
        # After softening the push rod can penetrate the specimen.
        drops = np.flatnonzero(np.maximum.accumulate(strain) - strain > 0.001)
        if drops.size:
            end = np.argmax(strain[:drops[0] + 1]) + 1
            temperature, strain = temperature[:end], strain[:end]
    grid = np.arange(np.ceil(temperature[0]), np.floor(temperature[-1]) + 1)
    return pd.Series(np.interp(grid, temperature, strain), index=grid)


def grain_axis(remark):
    # Para/Perp describe grain at the specimen face; Para can include two cuts.
    remark = remark.lower()
    for axis in ("tangential", "radial", "axial", "longitudinal"):
        if axis in remark:
            return "axial" if axis == "longitudinal" else axis
    if "grain perpendicular to sample surface" in remark:
        return "axial"
    if "grain parallel to sample surface" in remark:
        return "radial"
    return ""


def condition(path, remark=""):
    if not path.parent.name.endswith("K_min"):
        match = re.fullmatch(r"(?:ExpDat_)?(.+)_([^_]+)_(\d+(?:\.\d+)?)K_\d{6}_R\d+(?:-\d+)?", path.stem)
        if not match:
            raise ValueError(f"{path}: cannot identify DIL heating program")
        sample, gas, rate = match.groups()
        sample = sample.replace("_ExpDat_", "_").removesuffix("_DIL")
        folder = path.parent.parent if path.parent.name == "DIL" else path.parent
    else:
        sample = path.stem.split("_DIL_")[0]
        folder = path.parents[3]
        gas = path.parent.parent.name
        rate = path.parent.name.removesuffix("K_min")
    fields = specimen_suffix(sample, folder.name).split("_")
    preparation = "_".join(f for f in fields if not re.fullmatch(r"[SR]\d+", f, re.IGNORECASE))
    alias = sample if sample.casefold() != folder.name.replace(" ", "_").casefold() else ""
    label = specimen_label(path, preparation, specialization=grain_axis(remark), direction_source=alias)
    # The instrument notes also use the spelling "inluding".
    binder = re.search(r"\b((?:not )?(?:inc?luding|contains?)|with(?:out)?) (?:the )?binder interface\b",
                       remark, re.IGNORECASE)
    if binder and "binder" not in label.casefold():
        excluded = binder[1].lower().startswith(("not ", "without"))
        label = ", ".join(filter(None, (label, "without binder" if excluded else "with binder")))
    return ", ".join(filter(None, (gas, f"{float(rate):g} K/min", label)))


def summarize(paths, truncate):
    import pandas as pd

    groups = defaultdict(list)
    labels = {}
    for path in paths:
        temperature, strain, remark = read_export(path)
        curve = strain_curve(temperature, strain, truncate)
        if len(curve) < 2:
            print(f"Skipping {path.name}: fewer than two usable whole-degree temperatures")
            continue
        label = condition(path, remark)
        groups[labels.setdefault(label.casefold(), label)].append(curve)

    results = {}
    for label, curves in sorted(groups.items(), key=lambda pair: pair[0].casefold()):
        values = pd.concat(curves, axis=1).sort_index()
        results[label] = pd.DataFrame({
            "mean": values.mean(axis=1), "sd": values.std(axis=1), "n": values.count(axis=1),
        })
    return results


def series(results):
    for i, (label, frame) in enumerate(results.items()):
        mean, spread = frame["mean"], 2 * frame["sd"]
        yield label, COLORS[i % len(COLORS)], mean, mean - spread, mean + spread, frame["n"]


def dil_files(folder):
    # A generated table in DIL must not hide measurements in <material>/<material>/DIL.
    for source in (folder, folder / folder.name):
        paths = csv_files(source, "DIL/*/*K_min/*_DIL_*Data*.csv") or csv_files(source, "DIL/*_R[0-9]*.csv")
        if paths:
            return paths
    return []


def write_table(results, target):
    import pandas as pd

    groups = {}
    for label, frame in results.items():
        groups[label] = pd.DataFrame({
            "Mean dL/L0": frame["mean"].map("{:.5g}".format),
            "SD dL/L0": frame["sd"].map("{:.5g}".format, na_action="ignore").fillna("N/A"),
        })
    target.parent.mkdir(exist_ok=True)
    write_variation_table(groups, target)


def run(plot, extension):
    parser = argparse.ArgumentParser(description=f"Plot dilatometry dL/L0 as {extension.upper()}.")
    parser.add_argument("--full-range", action="store_true", help="Include measurements after softening")
    args, cache = plot_options(parser, "DIL", plot, __file__)
    website = extension == "html" and website_output(args)
    count = 0
    for folder in materials(args):
        material = folder.name if args.data_dir.name == "01_Data" else folder.name.replace(" ", "_")
        paths = dil_files(folder)
        if not paths and args.data_dir.name != "01_Data":
            paths = csv_files(folder, "ExpDat_*.csv") + csv_files(folder, f"{material}_ExpDat_*.csv")
        if not paths:
            continue
        full_range = args.full_range and material in SOFTENING_MATERIALS
        suffix = "_Full_Range" if full_range else ""
        warning = source_warning(folder, paths)
        job = cache.check(folder, paths, variant=suffix, context=warning)
        if not job:
            continue
        print(f"{material} DIL")
        truncate = material in SOFTENING_MATERIALS and not full_range
        results = summarize(paths, truncate)
        if not results:
            continue
        caption = "Pre-softening" if truncate else "Full range, including shrinkage"
        target = args.output_dir / material / "DIL" / f"{material}_Relative_Length_Change{suffix}.{extension}"
        target.parent.mkdir(parents=True, exist_ok=True)
        plot(material, results, warning + caption, cache.version, job.output(target))
        if website:
            write_table(results, job.output(folder / "DIL" / target.name))
        job.complete()
        count += 1
    if not count and not cache.skipped:
        parser.error(f"No plottable DIL tests for {args.material or 'any material'} in {args.data_dir}")
    print(f"Wrote {count} {extension.upper()} plots under {args.output_dir}; {cache.skipped} materials up to date")
