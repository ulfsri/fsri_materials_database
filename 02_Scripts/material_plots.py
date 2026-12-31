"""Repository paths, specimen labels and tables shared by the material plotters."""

import re
from inspect import getfile
from pathlib import Path

from incremental_plots import PlotCache, input_files

ROOT = Path(__file__).resolve().parents[1]
TEMPERATURE = "Temperature (\u00b0C)"
csv_files = input_files


def specimen_suffix(sample, *materials):
    """Return only fields after the full material name, not words within it."""
    sample = sample.replace(" ", "_")
    for material in materials:
        prefix = material.replace(" ", "_") + "_"
        if material and sample.casefold().startswith(prefix.casefold()):
            return sample[len(prefix):]
    return ""


def specimen_qualifiers(path):
    """Recognize whole specimen fields, not dates, run numbers or instrument codes."""
    path = Path(path)
    # Black_PMMA is a material; PMMA_Black is a variant of PMMA.
    stem = specimen_suffix(path.stem, *(parent.name for parent in path.parents)) or path.stem
    labels = []
    for field in stem.split("_"):
        if field.casefold() in {"black", "char", "edge", "face", "joint", "coated", "uncoated"}:
            labels.append(field.capitalize())
        elif re.fullmatch(r"CAPAChar\d+", field, re.IGNORECASE):
            labels.append("CAPAChar" + field[8:])
    return tuple(dict.fromkeys(labels))


def specimen_label(path, preparation, orientation="", specialization="", *, direction_source=""):
    qualifiers = specimen_qualifiers(path)
    fields = (preparation or direction_source).split("_")
    trailing = {q.casefold() for q in qualifiers}
    while fields and fields[-1].casefold() in trailing:
        fields.pop()
    # Only a terminal direction overrides instrument aliases such as Normal_Grain.
    match = re.search(r"(?:^|_)(Parallel|Perpendicular|Para|Perp)(?:_Grain)?$", "_".join(fields), re.IGNORECASE)
    if match:
        orientation = "Parallel" if match[1].casefold().startswith("para") else "Perpendicular"
        preparation = preparation[:match.start()]
    elif orientation:
        field = re.escape(orientation.replace(" ", "_"))
        preparation = re.sub(rf"(?:^|_){field}(?=_|$)", "", preparation, flags=re.IGNORECASE).strip("_")

    labels = []
    for field in (orientation, preparation, specialization, *qualifiers):
        label = field.replace("_", " ").strip()
        if not label or label.casefold() == "unspecified":
            continue
        if not any(f" {label.casefold()} " in f" {other.casefold()} " for other in labels):
            labels.append(label)
    return ", ".join(labels)


def website_output(args):
    return args.data_dir.name == "01_Data" and args.output_dir.resolve() == args.data_dir.parent / "03_Charts"


def write_variation_table(groups, target):
    """Join formatted mean/SD pairs on numeric temperature, in chart legend order."""
    import pandas as pd

    table = pd.concat(groups, axis=1).sort_index()
    table.index = table.index.map("{:g}".format)
    table.index.name = TEMPERATURE
    # Missing temperatures stay blank; N/A indicates a measured mean with no SD.
    html = table.reset_index(col_level=1).to_html(index=False, border=0, na_rep="")
    Path(target).write_text(html, encoding="utf-8", newline="")


def plot_options(parser, apparatus, plot, *dependencies):
    parser.add_argument("--data-dir", type=Path, help="Material root (default: 01_Data)")
    parser.add_argument("--output-dir", type=Path, help="Chart root (default: 03_Charts)")
    parser.add_argument("--material", help="Only plot this material directory")
    parser.add_argument("--force", action="store_true", help="Regenerate even current plots")
    args = parser.parse_args()

    root = ROOT
    if args.data_dir is None:
        # A development checkout may have no instrument data of its own.
        database = ROOT.with_name("fsri_materials_database")
        if not any((ROOT / "01_Data").glob(f"*/{apparatus}")) and (database / "01_Data").is_dir():
            root = database
        args.data_dir = root / "01_Data"
    else:
        args.data_dir = args.data_dir.resolve()
        if args.data_dir.name == "01_Data":
            root = args.data_dir.parent
    if not args.data_dir.is_dir():
        parser.error(f"Data directory not found: {args.data_dir}")
    if args.output_dir is None:
        args.output_dir = root / "03_Charts"
    print(f"Reading {apparatus} data from {args.data_dir}")
    cache = PlotCache(getfile(plot), dependencies=(__file__, *dependencies),
                      output_dir=args.output_dir, force=args.force,
                      repository=root if (root / ".git").exists() else ROOT)
    return args, cache


def materials(args):
    for folder in sorted(args.data_dir.iterdir(), key=lambda p: p.name.casefold()):
        if folder.name.startswith(".") or not folder.is_dir():
            continue
        if args.material and args.material not in (folder.name, folder.name.replace(" ", "_")):
            continue
        yield folder


def source_conflicts(folder, paths):
    """Files whose presence under another material affects the chart caption or eligibility."""
    conflicts = []
    for path in paths:
        prefix = path.stem.partition("_")[0]
        other = folder.parent / prefix / path.relative_to(folder)
        # The reduced export moves the replicate number after the model name.
        if path.parent.name == "LFA" and not other.is_file():
            other = other.with_name(re.sub(r"_(\d+)_Standard\.csv$", r"_Standard_R\1.csv", path.name))
        if prefix.casefold() != folder.name.casefold() and other.is_file():
            conflicts.append(path)
    return conflicts


def source_warning(folder, paths):
    """Flag instrument files also filed under the material named in their prefix."""
    conflicts = {path.stem.partition("_")[0] for path in source_conflicts(folder, paths)}
    if not conflicts:
        return ""
    warning = f"Check {folder.name}: files labeled {', '.join(sorted(conflicts))}"
    print(f"WARNING: {warning}")
    return warning + "  |  "
