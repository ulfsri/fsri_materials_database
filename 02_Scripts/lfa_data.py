"""Read NETZSCH and reduced MaP laser flash tests for the PDF and HTML plotters."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import mean, stdev
from urllib.parse import quote

from material_plots import (
    TEMPERATURE,
    csv_files,
    materials,
    plot_options,
    source_warning,
    specimen_label,
    specimen_suffix,
    website_output,
    write_variation_table,
)

DIFFUSIVITY = "Thermal Diffusivity (mm\N{SUPERSCRIPT TWO}/s)"
HEADERS = {
    "Setpoint Temperature (C)": "setpoint_C",
    "Mean Diffusivity (mm2/s)": "mean_diffusivity_mm2_s",
}
COLORS = ("#ff0000", "#008000", "#0000ff", "#800080", "#ffa500", "#008080")


@dataclass
class Test:
    condition: str
    review: bool
    points: dict[float, float]


def sample_variant(material, identity, fallback=""):
    # Reduced exports end in _Standard_R7; native ones can end in _7_Standard.
    fields = specimen_suffix(identity, material, fallback).split("_")
    if len(fields) >= 2 and fields[-1].casefold() == "standard" and fields[-2].isdigit():
        fields.pop(-2)
    while fields and re.fullmatch(r"Standard|LFA|[RS]\d+|\d{6}(?:\d{2})?", fields[-1], re.IGNORECASE):
        fields.pop()
    return "_".join(fields)


def condition(path, orientation, specialization="", *, material=""):
    preparation = sample_variant(path.parent.parent.name, path.stem, material)
    return specimen_label(path, preparation, orientation, specialization)


def read_netzsch(path: Path) -> Test | None:
    with path.open(encoding="cp1252", newline="") as stream:
        reader = csv.reader(stream)
        meta = {}
        for row in reader:
            if row and row[0] == "##Results":
                break
            if len(row) >= 2:
                meta[row[0]] = row[1].strip()
        header = next(reader, [])
        try:
            temp = header.index("#Temperature/\u00b0C")
            alpha = header.index("#Diffusivity/(mm^2/s)")
            if meta["#CalcCode"].split()[0].casefold() != "standard":
                print(f"Skipping non-standard LFA export: {path.name}")
                return None
            identity = meta["#Identity"]
            points = {}
            for row in reader:
                if not row or row[0] != "#Mean" or not row[alpha].strip():
                    continue
                # The instrument reports measured temperatures just off the nominal setpoint.
                temperature = round(float(row[temp]))
                value = float(row[alpha])
                if not math.isfinite(value) or temperature in points:
                    raise ValueError("non-finite diffusivity or repeated nominal setpoint")
                points[temperature] = value
        except (KeyError, IndexError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}:{reader.line_num}: invalid LFA results: {exc}") from exc

    material = path.parents[1].name
    label = condition(path, sample_variant(material, identity), material=meta.get("#Material", ""))
    return Test(label, False, points)


def read_test(path: Path) -> Test | None:
    with path.open("rb") as stream:
        if stream.readline().startswith(b"##Thermal_diffusivity"):
            return read_netzsch(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        meta = {}
        for row in reader:
            if not row or row[0] == "##":
                continue
            if not row[0].startswith("#"):
                if reader.line_num != 1 or len(row) < 2 or any(row[2:]):
                    break
                row = next(reader, [])
                if not row or row[0] != "#sample_name":
                    raise ValueError(f"{path}:1: invalid LFA header")
                print(f"WARNING: {path.name}:1: ignoring malformed leading metadata before #sample_name")
            if len(row) < 2 or any(row[2:]):
                raise ValueError(f"{path}:{reader.line_num}: invalid LFA metadata")
            meta[row[0]] = row[1]
        else:
            raise ValueError(f"{path}: missing LFA table")

        # Both the compact export and the detailed export use nominal setpoints.
        fields = [HEADERS.get(name, name) for name in row]
        missing = {"setpoint_C", "mean_diffusivity_mm2_s"} - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")

        points = {}
        for row in reader:
            if not row:
                continue
            if len(row) != len(fields):
                raise ValueError(f"{path}:{reader.line_num}: incomplete LFA row")
            record = dict(zip(fields, row))
            if not record["mean_diffusivity_mm2_s"].strip():
                continue  # No reported shots at this setpoint.
            try:
                temperature = float(record["setpoint_C"])
                diffusivity = float(record["mean_diffusivity_mm2_s"])
                if not math.isfinite(temperature) or not math.isfinite(diffusivity):
                    raise ValueError("non-finite LFA value")
                if temperature in points:
                    raise ValueError(f"duplicate setpoint {temperature:g} C in one replicate")
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
            points[temperature] = diffusivity

    try:
        orientation = meta["#orientation"].strip()
        specialization = meta.get("#specialization", "").strip()
        if not specialization and orientation.lower() == "unspecified":
            variant = sample_variant(meta.get("#material", ""), meta.get("#identity", ""))
            if variant in ("Melt", "Sub_Melt"):
                specialization = variant
        label = condition(path, orientation, specialization, material=meta.get("#material", ""))
        return Test(label, int(meta["#shots_review"]) > 0, points)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: invalid LFA metadata: {exc}") from exc


def series(tests, material="Mean"):
    groups = defaultdict(lambda: defaultdict(list))
    labels = {}
    for test in tests:
        name = test.condition.replace("_", " ")
        key = name.casefold()
        labels.setdefault(key, name)
        for temperature, value in test.points.items():
            groups[key][temperature].append(value)

    for i, (key, readings) in enumerate(sorted(groups.items())):
        label = labels[key] or ("Mean" if len(groups) == 1 else material.replace("_", " "))
        temperatures = sorted(readings)
        means = [mean(readings[t]) for t in temperatures]
        sd = [stdev(readings[t]) if len(readings[t]) > 1 else None for t in temperatures]
        yield label, COLORS[i % len(COLORS)], temperatures, means, sd


def bands(temperatures, means, sd):
    # Never bridge a setpoint where only one replicate contributed.
    points = zip(temperatures, means, sd)
    for available, segment in groupby(points, key=lambda p: p[2] is not None):
        if available:
            yield tuple(zip(*((t, m - 2 * s, m + 2 * s) for t, m, s in segment)))


def caption(tests):
    text = "Replicate mean \N{PLUS-MINUS SIGN} 2 SD where available"
    if any(test.review for test in tests):
        text += "  |  Includes provisional shots"
    return text


def write_tables(table, target):
    """Write the single website table before retiring generated per-curve pages."""
    groups = table.groupby("Condition", sort=False)
    if len(groups) == 1:
        html = table.to_html(index=False, border=0, formatters={TEMPERATURE: "{:g}".format})
        target.write_text(html, encoding="utf-8", newline="")
    else:
        write_variation_table({
            label: rows.drop(columns="Condition").set_index(TEMPERATURE) for label, rows in groups
        }, target)

    # Only retire obsolete variation files bearing their own generated filename.
    for path in target.parent.iterdir():
        if not path.name.startswith(target.stem + "_") or path.suffix != ".html":
            continue
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                generated = stream.readline().rstrip(b"\r\n") == f'<section data-lfa-table="{quote(path.name)}">'.encode()
            if generated:
                path.unlink()


def run(plot, extension):
    parser = argparse.ArgumentParser(description=f"Plot LFA diffusivity as {extension.upper()}.")
    args, cache = plot_options(parser, "LFA", plot, __file__)
    website = website_output(args)
    count = 0
    for folder in materials(args):
        material = folder.name
        paths = csv_files(folder, "LFA/*.csv")
        if not paths:
            continue
        warning = source_warning(folder, paths)
        job = cache.check(folder, paths, context=warning)
        if not job:
            continue
        print(f"{material} LFA")
        tests = [read_test(path) for path in paths]
        tests = [test for test in tests if test is not None and test.points]
        if not tests:
            print(f"Skipping {material}: no reported diffusivity")
            continue
        target = args.output_dir / material / "LFA" / f"{material}_Thermal_Diffusivity.{extension}"
        target.parent.mkdir(parents=True, exist_ok=True)
        table = plot(material, tests, warning + caption(tests), cache.version, job.output(target))
        if website and table is not None:
            write_tables(table, job.output(folder / "LFA" / target.name))
        job.complete()
        count += 1
    if not count and not cache.skipped:
        parser.error(f"No plottable LFA tests for {args.material or 'any material'} in {args.data_dir}")
    print(f"Wrote {count} {extension.upper()} plots under {args.output_dir}; {cache.skipped} materials up to date")
