"""Track successful material plots without loading the scientific stack on a cache hit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import stat
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile


def input_files(folder, pattern):
    return sorted(p for p in folder.glob(pattern) if not p.name.startswith((".", "~$")) and p.is_file())


def output_exists(path):
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


@contextmanager
def atomic_write(path):
    path.parent.mkdir(exist_ok=True)
    temp = NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    try:
        with temp:
            yield temp
        # A reader can briefly block atomic replacement on Windows.
        retries = 5
        for attempt in range(retries + 1):
            try:
                os.replace(temp.name, path)
                break
            except PermissionError as error:
                if attempt == retries or getattr(error, "winerror", None) not in (5, 32):
                    raise
                time.sleep(0.02 * 2**attempt)
    finally:
        Path(temp.name).unlink(missing_ok=True)


@dataclass
class PlotJob:
    cache: PlotCache
    material: str
    paths: list[Path]
    variant: str
    key: str
    signature: str
    outputs: list[str] = field(default_factory=list)

    def output(self, path):
        """Register the actual target at the write site, including conditional tables."""
        self.outputs.append(os.path.abspath(path))
        return path

    def complete(self, *flags):
        if not self.outputs or not all(map(output_exists, self.outputs)):
            raise RuntimeError(f"{self.material}: missing or empty plot output: {self.outputs}")
        entry = {"signature": self.signature, "outputs": self.outputs}
        if flags:
            entry["flags"] = flags
            self.cache.flags[self.material].update(flags)
        self.cache.entries[self.key] = entry
        self.cache.save()


class PlotCache:
    def __init__(self, script, *, dependencies=(), output_dir="../03_Charts", force=False, repository=None):
        script = Path(script).resolve()
        self.path = script.parent / ".plot_cache" / f"{script.stem}.json"
        self.output_dir = Path(output_dir).resolve()
        self.repository = repository
        self.force = force
        self.skipped = 0
        self.flags = defaultdict(set)
        self.jobs = []
        self.code = hashlib.sha256()
        for source in (Path(__file__), script, *map(Path, dependencies)):
            self.code.update(source.name.encode())
            self.code.update(hashlib.sha256(source.read_bytes()).digest())
        try:
            self.entries = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(self.entries, dict):
                raise ValueError("expected a JSON object")
        except FileNotFoundError:
            self.entries = {}
        except ValueError as error:
            print(f"WARNING: rebuilding invalid plot cache {self.path}: {error}")
            self.entries = {}

    @cached_property
    def version(self):
        """Look up the figure annotation once, and only if a chart is actually drawn."""
        import git

        repo = git.Repo(self.repository, search_parent_directories=True)
        return repo.git.rev_parse("--short", "HEAD")

    def check(self, folder, paths, *, variant="", context=""):
        """Return work before reading measurements; never mark a plot done on a skip or exception."""
        key = str(self.output_dir / folder.name / variant)
        digest = self.code.copy()
        digest.update(context.encode())
        for path in sorted(paths):
            info = path.stat()
            digest.update(json.dumps([os.path.abspath(path), info.st_size, info.st_mtime_ns]).encode())
        signature = digest.hexdigest()
        entry = self.entries.get(key)
        if (not self.force and isinstance(entry, dict) and entry.get("signature") == signature
                and isinstance(entry.get("outputs"), list) and entry["outputs"]
                and all(isinstance(p, str) and output_exists(p) for p in entry["outputs"])):
            self.skipped += 1
            self.flags[folder.name].update(entry.get("flags", ()))
            return None

        # A failed refresh must not make a partially rewritten file look current.
        if key in self.entries:
            del self.entries[key]
            self.save()
        return PlotJob(self, folder.name, paths, variant, key, signature)

    def save(self):
        with atomic_write(self.path) as stream:
            json.dump(self.entries, stream, indent=2, sort_keys=True)

    def save_status(self):
        """Restore website availability flags even when charts were already current."""
        path = Path("Utilities/material_status.csv")
        default_columns = [
            "material", "Wet_cp", "Dry_cp", "Wet_k", "Dry_k", "STA_MLR", "CONE_MLR_25",
            "CONE_MLR_50", "CONE_MLR_75", "CONE_HRRPUA_25", "CONE_HRRPUA_50", "CONE_HRRPUA_75",
            "CO_Yield", "MCC_HRR", "Soot_Yield", "MCC_HoC", "Cone_HoC", "HoR", "HoG",
            "MCC_Ign_Temp", "Melting_Temp", "Emissivity", "Full_JSON", "Picture",
        ]
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                if not columns or "material" not in columns:
                    raise ValueError(f"{path}: missing material column")
                rows = {row["material"]: row for row in reader}
            changed = False
        else:
            columns = default_columns
            rows = {}
            changed = True
        for folder in sorted(Path("../01_Data").iterdir(), key=lambda p: p.name.casefold()):
            if not folder.name.startswith(".") and folder.is_dir() and folder.name not in rows:
                rows[folder.name] = {c: "False" for c in columns if c in default_columns}
                rows[folder.name]["material"] = folder.name
                changed = True
        for material, flags in self.flags.items():
            for flag in flags:
                if flag not in columns:
                    columns.append(flag)
                if rows[material].get(flag) != "True":
                    rows[material][flag] = "True"
                    changed = True
        if changed:
            with atomic_write(path) as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows.values())


def legacy_inputs(folder, apparatus):
    if apparatus == "HFM":
        tests = [p for p in input_files(folder, "HFM/*.tst")
                 if not p.name.lower().endswith("_temp.tst") and "superseded" not in p.name.lower()
                 and {"wet", "dry"}.intersection(p.stem.lower().split("_"))]
        yield "conductivity", [p for p in tests if "conductivity" in p.name.lower()]
        heat = [p for p in tests if "heatcapacity" in p.name.lower()]
        density = [p for p in input_files(folder, "HFM/*.csv")
                   if "Density" in p.name and "Summary" not in p.name and "Ignition" not in p.name]
        if density and heat:
            yield "specific_heat", heat + density
    elif apparatus == "Cone":
        files = input_files(folder, "Cone/*.csv")
        scans = [p for p in files if "scan" in p.name.lower()]
        if scans:
            yield "", scans + [p for p in files if "scalar" in p.name.lower() or p.name == "hf_list.csv"]
    else:
        patterns = {
            "ATR": "FTIR/ATR/*.tst", "IS": "FTIR/IS/*.dpt", "MCC": "MCC/*.txt",
            "STA": "STA/N2/*/*.csv", "Furniture": "Furniture_Calorimeter/*.csv",
        }
        if apparatus == "STA":
            from Utilities import sta_paths

            folder = sta_paths.material_directory(folder.parent, folder.name)
        paths = input_files(folder, patterns[apparatus])
        if apparatus == "STA" and not any("Meta" not in p.name for p in paths):
            return
        if apparatus == "MCC" and not any("mass" not in p.name.lower() for p in paths):
            return
        if apparatus == "IS" and not all(any(tag in p.name for p in paths) for tag in ("_S_", "_T_")):
            return
        yield "", paths


def legacy_plots(script, apparatus, *, dependencies=(), website=False, only=None):
    parser = argparse.ArgumentParser(description=f"Plot changed {apparatus} measurements.")
    parser.add_argument("--force", action="store_true", help="Regenerate even current plots")
    args = parser.parse_args()
    cache = PlotCache(script, dependencies=dependencies, force=args.force)
    for folder in sorted(Path("../01_Data").iterdir(), key=lambda p: p.name.casefold()):
        if folder.name.startswith(".") or (only and folder.name != only) or not folder.is_dir():
            continue
        for variant, paths in legacy_inputs(folder, apparatus):
            if paths:
                job = cache.check(folder, paths, variant=variant)
                if job:
                    cache.jobs.append(job)
    print(f"{apparatus}: {len(cache.jobs)} to process, {cache.skipped} up to date")
    if not cache.jobs:
        if website:
            cache.save_status()
        raise SystemExit(0)
    return cache
