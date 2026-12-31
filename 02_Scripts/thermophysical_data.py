"""Combine room-temperature density, DIL, STA and LFA on a common temperature grid."""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import dil_data
import lfa_data
from dil_data import dil_files as dil_inputs
from material_plots import (
    ROOT,
    csv_files,
    materials,
    plot_options,
    source_conflicts,
    source_warning,
    specimen_qualifiers,
)

if TYPE_CHECKING:
    import pandas as pd

# The database and the analysis library are often checked out side by side.
MAP_SRC = Path(os.environ.get("FSRI_MAP_SRC", ROOT.parent / "fsri_map" / "src"))
if (MAP_SRC / "fsri_materials").is_dir():
    sys.path.insert(0, str(MAP_SRC))
elif "FSRI_MAP_SRC" in os.environ:
    raise ImportError(f"FSRI_MAP_SRC must point to the src directory containing fsri_materials: {MAP_SRC}")

MAP_REQUIRED = ("These plots require the current fsri_map library (STA observations and density readers). "
                "Install it or set FSRI_MAP_SRC to its src directory.")
DENSITY = "Density"
CONDUCTIVITY = "Thermal Conductivity"
UNITS = {DENSITY: "kg/m\u00b3", CONDUCTIVITY: "W/(m K)"}
MAX_LFA_INTERVAL_C = 100.0
STA_DATA = "STA/*/*K_min/*_STA_*Data*.csv"


def analysis_sources():
    """Fingerprint the same analysis code on cold and warm runs, including lazy imports."""
    spec = find_spec("fsri_materials")
    if spec is None or spec.origin is None:
        raise ImportError(MAP_REQUIRED)
    package = Path(spec.origin).parent
    yield Path(spec.origin)
    for module in ("sta", "properties", "hfm", "lfa", "dil", "cone"):
        yield from sorted((package / module).glob("*.py"))


@cache
def property_options():
    try:
        from fsri_materials.properties import PropertyOptions
    except ImportError as exc:
        raise ImportError(MAP_REQUIRED) from exc
    return PropertyOptions()


@dataclass(frozen=True)
class Reference:
    mean: float
    sd: float
    source: str


@dataclass
class Curve:
    label: str
    conditions: str
    data: pd.DataFrame
    notes: tuple[str, ...] = ()


def metadata(path):
    fields = {}
    with path.open(encoding="latin-1", newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            if row[0] in ("##", "##Results") or row[0].startswith("##Temp"):
                break
            if len(row) >= 2 and row[0].startswith("#"):
                fields[row[0].strip().rstrip(":").lower()] = row[1].strip()
    return fields


def reference(values, source):
    import numpy as np

    values = np.asarray(values, dtype=float)
    if not values.size or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Invalid room-temperature density from {source}")
    return Reference(values.mean(), values.std(ddof=1) if len(values) > 1 else np.nan, source)


def room_density(folder, variant, dil_headers, lfa_paths):
    import numpy as np
    from fsri_materials.hfm import read_density
    from fsri_materials.properties import (
        cone_specimen_densities,
        material_json_density,
        parse_dil_remark,
    )

    for condition in ("Dry", "Wet"):
        paths = csv_files(folder, f"HFM/*_Density_{condition}_R*.csv")
        selected = [p for p in paths if specimen_qualifiers(p) == variant
                    and p.name.casefold().startswith(folder.name.casefold() + "_")]
        if selected:
            return reference([read_density(p).density_kg_m3 for p in selected], f"HFM {condition.lower()}")
        if paths and not variant:
            print(f"WARNING: {folder.name}: no matching {condition} HFM density; check {paths[0].name}")

    cone = cone_specimen_densities(folder / "Cone")
    values = [r.density_kg_m3 for r in cone.itertuples()
              if not r.excluded and specimen_qualifiers(folder / "Cone" / r.file) == variant]
    if values:
        return reference(values, "cone geometry")

    # More than one flash export can refer to the same room-temperature specimen.
    specimens = {}
    for path in lfa_paths:
        fields = metadata(path)
        if fields.get("#density_kg_m3"):
            specimens[fields.get("#runsheet_row") or path] = float(fields["#density_kg_m3"])
        elif fields.get("#ref_density /(g/cm^3)"):
            specimens[fields.get("#sample") or path] = 1000 * float(fields["#ref_density /(g/cm^3)"])
    if specimens:
        return reference(list(specimens.values()), "LFA specimens")

    if not variant:
        density = material_json_density(folder)
        if density is not None:
            return reference([density], "material record")

    for fields in dil_headers.values():
        mass = parse_dil_remark(fields.get("#remark", "")).get("mass_mg")
        diameter = fields.get("#sample diameter /mm")
        length = fields.get("#sample length /mm")
        if mass and diameter and length and float(diameter) > 0 and float(length) > 0:
            volume = np.pi * (float(diameter) / 2) ** 2 * float(length)
            values.append(1000 * mass / volume)
    if values:
        return reference(values, "DIL (cylinders assumed)")
    raise ValueError("no matching room-temperature density")


def direction(path, fields):
    axis = dil_data.grain_axis(fields.get("#remark", ""))
    if axis:
        return axis
    sample = path.stem.split("_DIL_")[0].lower().split("_")
    for field in reversed(sample):
        if field in ("axial", "longitudinal", "perp", "perpendicular"):
            return "axial"
        if field in ("radial", "para", "parallel"):
            return "radial"
        if field == "tangential":
            return field
    return "isotropic"


def volume_ratio(ramps):
    """Product of directional mean L(T)/L(T0), with first-order relative variance."""
    import numpy as np
    import pandas as pd

    if set(ramps) == {"isotropic"}:
        powers = {"isotropic": 3}
        model = "isotropic"
    elif set(ramps) == {"axial", "radial", "tangential"}:
        powers = dict.fromkeys(ramps, 1)
        model = "axial \u00d7 radial \u00d7 tangential"
    elif set(ramps) in ({"axial", "radial"}, {"axial", "tangential"}):
        transverse = next(axis for axis in ramps if axis != "axial")
        powers = {"axial": 1, transverse: 2}
        model = f"axial \u00d7 {transverse}\u00b2 (assumed)"
    else:
        raise ValueError(f"incomplete or ambiguous DIL directions: {', '.join(ramps)}")

    start = max(c.index[0] for curves in ramps.values() for c in curves)
    if start > 60:
        raise ValueError(f"no common near-ambient DIL reference (first common start {start:g} C)")
    end = min(max(c.index[-1] for c in curves) for curves in ramps.values())
    if end <= start:
        raise ValueError("no common DIL range across the measured directions")
    grid = np.arange(start, end + 1)
    volume = pd.DataFrame({"ratio": 1.0, "rel_var": 0.0}, index=grid)
    for axis, exponent in powers.items():
        strain = pd.concat(ramps[axis], axis=1).reindex(grid)
        lengths = (1 + strain) / (1 + strain.loc[start])
        mean = lengths.mean(axis=1)
        volume["ratio"] *= mean**exponent
        # A repeated transverse axis is the same estimate, not an independent sample.
        volume["rel_var"] += (exponent * lengths.std(axis=1) / mean) ** 2
    return volume, model


def density_curve(ref, volume, aggregate):
    import numpy as np
    import pandas as pd

    mass = aggregate.normalized_mass
    data = pd.DataFrame({"mass": mass.mean, "mass_sd": mass.standard_deviation}, index=aggregate.temperature_c)
    data = data.join(volume, how="inner")
    valid = (data["mass"] > 0) & (data["ratio"] > 0)
    if not valid.any():
        raise ValueError("no overlap between positive STA mass and usable DIL lengths")
    data["mean"] = ref.mean * data["mass"].where(valid) / data["ratio"]
    data["sd"] = data["mean"] * np.sqrt(
        (ref.sd / ref.mean) ** 2 + (data["mass_sd"] / data["mass"]) ** 2 + data["rel_var"]
    )
    return data


def apparent_heat_capacity(runs, aggregate):
    """Use the STA event baselines, never a straight line through an unsupported mask."""
    import numpy as np
    import pandas as pd
    from fsri_materials import sta
    from fsri_materials.properties import sta_specific_heat_points

    grid = aggregate.temperature_c
    onset = sta.consensus_onset(runs, aggregate.heating_rate_k_min)
    samples = {}
    filled = np.zeros(len(grid), dtype=bool)
    for run in runs:
        obs = sta.sta_observations(run, onset_result=onset)
        cp = obs.apparent_cp
        smooth = sta.smooth_apparent_cp(cp.temperature_c, cp.apparent_cp_j_g_k, segment_labels=cp.source)
        values = np.interp(grid, cp.temperature_c, smooth.smoothed_cp_j_g_k, left=np.nan, right=np.nan)
        samples[run.run.data_source] = values
        baseline = np.isin(cp.source, ("melting", "decomposition"))
        filled |= np.isfinite(values) & (np.interp(grid, cp.temperature_c, baseline.astype(float)) > 0)
        if obs.decomposition is None or not obs.decomposition.baseline.converged:
            print(f"WARNING: {run.run.data_source.name}: no supported decomposition baseline")

    # The generic STA aggregate interpolates across NaNs; retain the per-run gaps instead.
    values = pd.DataFrame(samples, index=grid)
    stats = sta.ReplicateStatistics(values.mean(axis=1).to_numpy(), values.std(axis=1).to_numpy(),
                                    values.count(axis=1).to_numpy())
    points = sta_specific_heat_points(replace(aggregate, apparent_cp_j_g_k=stats),
                                      settling_c=property_options().sta_settling_c)
    if points is None:
        raise ValueError("no settled apparent STA heat capacity")
    mean, sd = points.at(grid)
    return pd.DataFrame({"cp": mean, "cp_sd": sd, "baseline": filled}, index=grid)


def conductivity_curve(density, heat, tests):
    import numpy as np
    import pandas as pd
    from fsri_materials.lfa import thermal_conductivity_w_m_k

    # Screen individual replicate means before pooling. Keep all-rejected setpoints as gaps.
    readings = pd.DataFrame([t.points for t in tests]).T.sort_index()
    low, high = property_options().plausible_diffusivity_mm2_s
    rejected = (readings < low) | (readings > high)
    readings = readings.mask(rejected)
    temperatures = readings.index.to_numpy()
    data = density[["mean", "sd"]].rename(columns={"mean": "rho", "sd": "rho_sd"}).join(heat)
    grid = data.index.to_numpy()
    data["alpha"] = np.interp(grid, temperatures, readings.mean(axis=1), left=np.nan, right=np.nan)
    data["alpha_sd"] = np.interp(grid, temperatures, readings.std(axis=1), left=np.nan, right=np.nan)
    # Two endpoint flashes (e.g. 25 and 900 C) do not resolve the intervening transitions.
    for left, right in itertools.pairwise(temperatures):
        if right - left > MAX_LFA_INTERVAL_C:
            data.loc[(grid > left) & (grid < right), "alpha"] = np.nan
    data["setpoint"] = np.isin(grid, temperatures)
    data["mean"] = thermal_conductivity_w_m_k(data["alpha"], data["rho"], data["cp"])
    data["sd"] = data["mean"] * np.sqrt(
        (data["alpha_sd"] / data["alpha"]) ** 2 + (data["rho_sd"] / data["rho"]) ** 2
        + (data["cp_sd"] / data["cp"]) ** 2
    )
    return data, int(rejected.sum().sum())


def programs(paths):
    groups = defaultdict(list)
    for path in paths:
        match = re.search(r"_([^_]+)_(\d+(?:\.\d+)?)K(?:Data)?_\d+_R", path.stem, re.IGNORECASE)
        if not match:
            raise ValueError(f"{path}: unrecognized heating program")
        gas, rate = match.groups()
        if path.parent.name.endswith("K_min") and (
            gas.upper() != path.parent.parent.name.upper() or float(rate) != float(path.parent.name.removesuffix("K_min"))
        ):
            raise ValueError(f"{path}: filename and folder heating programs disagree")
        groups[specimen_qualifiers(path), gas.upper(), float(rate)].append(path)
    return groups


def expansion(folder, headers):
    ramps = defaultdict(list)
    for path, fields in headers.items():
        source = fields.get("#material", "").replace(" ", "_")
        if (source and source.casefold() != folder.name.casefold()
                and path.name.casefold().startswith(source.casefold() + "_") and (folder.parent / source).is_dir()):
            raise ValueError(f"{path.name}: DIL filename and header identify {source}, not {folder.name}")
        strain = dil_data.strain_curve(*dil_data.read_ramp(path), folder.name in dil_data.SOFTENING_MATERIALS)
        if len(strain) < 2:
            print(f"Skipping {path.name}: insufficient pre-softening DIL data")
            continue
        ramps[direction(path, fields)].append(strain)
    return volume_ratio(ramps)


def conductivities(folder, flash, density, runs, aggregate):
    import numpy as np

    groups = defaultdict(list)
    for path in flash:
        test = lfa_data.read_test(path)
        if test is not None and test.points:
            groups[test.condition.replace("_", " ") or density.label].append(test)
    if not groups:
        print(f"Skipping {folder.name} conductivity: no matching LFA measurements")
        return
    heat = apparent_heat_capacity(runs, aggregate)
    reference_cp = heat.loc[60:150, "cp"].median()
    check_cp = np.isfinite(reference_cp) and not 500 <= reference_cp <= 4000
    if check_cp:
        print(f"WARNING: {folder.name}: median 60-150 C Cp = {reference_cp:.0f} J/(kg K)")
    for name, tests in sorted(groups.items()):
        data, rejected = conductivity_curve(density.data, heat, tests)
        notes = []
        if any(test.review for test in tests):
            notes.append("Provisional LFA")
            print(f"WARNING: {folder.name} ({name}): includes provisional LFA shots")
        if rejected:
            notes.append("LFA outliers excluded")
            print(f"WARNING: {folder.name} ({name}): excluded {rejected} LFA values outside "
                  f"{property_options().plausible_diffusivity_mm2_s} mm2/s")
        if check_cp:
            notes.append("Check STA heat-flow baseline")
        if not data["mean"].notna().any():
            print(f"Skipping {folder.name} conductivity ({name}): no overlap of density, settled STA Cp and LFA")
            continue
        if data["mean"].max() < 0:
            print(f"WARNING: skipping {folder.name} ({name}): all thermal conductivity means are negative")
            continue
        data = data.loc[data["mean"].first_valid_index():data["mean"].last_valid_index()]
        yield Curve(name, density.conditions, data, tuple(notes))


def calculate(folder, *, errors=None):
    charts = {DENSITY: [], CONDUCTIVITY: []}
    dil_files = dil_inputs(folder)
    if not dil_files or source_warning(folder, dil_files):
        return charts
    try:
        dil = programs(dil_files)
        gravimetry = programs(csv_files(folder, STA_DATA))
    except ValueError as error:
        print(f"Skipping {folder.name}: {error}")
        return charts
    common = dil.keys() & gravimetry.keys()
    for variant in sorted({key[0] for key in dil}):
        label = ", ".join(variant) or folder.name.replace("_", " ")
        choices = [key for key in common if key[0] == variant]
        if not choices:
            print(f"Skipping {folder.name} ({label}): no matching STA and DIL program")
            continue
        if len(choices) > 1:
            preferred = property_options().sta_heating_rate_k_min
            choices.sort(key=lambda k: (abs(k[2] - preferred), k[1] != "N2", k[2], k[1]))
        key = choices[0]
        _, gas, rate = key
        flash = [p for p in csv_files(folder, "LFA/*.csv") if specimen_qualifiers(p) == variant]
        if source_warning(folder, flash):
            flash = []
        try:
            headers = {p: metadata(p) for p in dil[key]}
            volume, model = expansion(folder, headers)
            ref = room_density(folder, variant, headers, flash)
            from fsri_materials import sta

            runs = [sta.reduce_run(sta.read_sta(p)) for p in gravimetry[key]]
            runs, screen = sta.screen_replicates(runs)
            if screen.excluded_run_ids:
                print(f"WARNING: {folder.name} STA: {screen.reason}")
            aggregate = sta.aggregate_runs(runs, step_c=1, screen_outliers=False)
            data = density_curve(ref, volume, aggregate)
        except (ValueError, FileNotFoundError) as error:
            print(f"Skipping {folder.name} ({label}): {error}")
            if errors is not None:
                errors.append(error)
            continue

        conditions = (f"STA/DIL: {gas}, {rate:g} K/min  |  {ref.source}: {ref.mean:.5g} kg/m\u00b3"
                      f"  |  {model}, L0 at {volume.index[0]:g} \u00b0C")
        density = Curve(label, conditions, data)
        charts[DENSITY].append(density)
        print(f"{folder.name}: {conditions}")
        try:
            charts[CONDUCTIVITY].extend(conductivities(folder, flash, density, runs, aggregate))
        except ValueError as error:
            print(f"Skipping {folder.name} conductivity: {error}")
            if errors is not None:
                errors.append(error)
    return charts


def smooth_display(values):
    """Smooth each supported stretch of the 1 C grid without mixing across gaps."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    result = values.to_numpy(dtype=float, copy=True)
    for span in np.ma.clump_unmasked(np.ma.masked_invalid(result)):
        length = span.stop - span.start
        if length >= 3:
            # Positive weights avoid overshoot. Fit the +/-3 sigma window to short runs.
            sigma = min(2.0, (length - 1) / 6)
            result[span] = gaussian_filter1d(result[span], sigma, mode="nearest", truncate=3)
    return result


def series(material, quantity, curves):
    import numpy as np

    for i, curve in enumerate(curves):
        data = curve.data.copy()
        if quantity == CONDUCTIVITY:
            negative = data["mean"] < 0
            if negative.any():
                print(f"WARNING: {material} ({curve.label}): omitted negative thermal conductivity at "
                      f"{negative.sum()} temperatures; minimum {data['mean'].min():.5g} W/(m K) at "
                      f"{data['mean'].idxmin():g} C")
                data.loc[negative, "mean"] = np.nan
        valid = data["mean"].notna()
        if not valid.any():
            continue
        data["mean"] = smooth_display(data["mean"])
        data["sd"] = smooth_display(data["sd"].where(valid))
        sd = data["sd"].astype(object).where(data["sd"].notna(), None)
        bands = lfa_data.bands(data.index, data["mean"], sd)
        if quantity == CONDUCTIVITY:
            lower = data["mean"] - 2 * data["sd"]
            below = lower < 0
            if below.any():
                print(f"WARNING: {material} ({curve.label}): clipped {below.sum()} negative conductivity lower "
                      f"bounds to zero; minimum {lower.min():.5g} W/(m K) at {lower.idxmin():g} C")
                bands = ((x, tuple(max(0, y) for y in lo), hi) for x, lo, hi in bands)
        isolated = valid & ~valid.shift(fill_value=False) & ~valid.shift(-1, fill_value=False)
        yield replace(curve, data=data), dil_data.COLORS[i % len(dil_data.COLORS)], bands, isolated


def run(plot, extension):
    parser = argparse.ArgumentParser(description=f"Plot calculated density and thermal conductivity as {extension.upper()}.")
    args, cache = plot_options(parser, "DIL", plot, __file__, dil_data.__file__, lfa_data.__file__, *analysis_sources())
    names = {p.name.casefold() for p in args.data_dir.iterdir() if p.is_dir()}
    count = 0
    for folder in materials(args):
        paths = dil_inputs(folder)
        if not paths:
            continue
        # A newly added material can turn an apparent DIL alias into a source conflict.
        peers = sorted(name for name in names - {folder.name.casefold()}
                       if any(p.name.casefold().startswith(name + "_") for p in paths))
        paths.extend(csv_files(folder, "LFA/*.csv"))
        conflicts = source_conflicts(folder, paths)
        for pattern in (STA_DATA, "STA/*/*K_min/*_STA_*Meta*.csv", "HFM/*_Density_Dry_R*.csv",
                        "HFM/*_Density_Wet_R*.csv", "Cone/*Scalar_*.csv", "Cone/*_Cone_Notes.csv", "material.json"):
            paths.extend(csv_files(folder, pattern))
        job = cache.check(folder, paths, context=str((conflicts, peers)))
        if not job:
            continue
        errors = []
        for quantity, curves in calculate(folder, errors=errors).items():
            if not curves:
                continue
            target = args.output_dir / folder.name / "Derived" / f"{folder.name}_{quantity.replace(' ', '_')}.{extension}"
            target.parent.mkdir(parents=True, exist_ok=True)
            plot(folder.name, quantity, curves, cache.version, job.output(target))
            count += 1
        if job.outputs and not errors:
            job.complete()
    if not count and not cache.skipped:
        parser.error(f"No plottable thermal properties for {args.material or 'any material'} in {args.data_dir}")
    print(f"Wrote {count} {extension.upper()} plots under {args.output_dir}; {cache.skipped} materials up to date")
