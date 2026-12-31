# Materials and Products Database
### Repository of materials and products properties and fire test data to improve fire modeling and fire investigation.

This project was supported in part by Award No. 2019-DU-BX-0018, awarded by the National Institute of Justice, Office of Justice Programs, U.S. Department of Justice. The opinions, findings, and conclusions or recommendations expressed in this publication / program / exhibition are those of the author(s) and do not necessarily reflect those of the Department of Justice.

***
***

__Cite this database:__ "McKinnon, M., Weinschenk, C., Dow, N., DiDomizio, M., and Madrzykowski, D. Materials and Products Database (Version 1.0.0), Fire Safety Research Institute, UL Research Institutes. Columbia, MD 21045, 2023."

__Cite the Technical Reference Guide:__ "McKinnon, M., Weinschenk, C., and Madrzykowski, D. Materials and Products Database - Technical Reference Guide, Fire Safety Research Institute, UL Research Institutes. Columbia, MD 21045, 2023."

__Cite the User Guide:__ "McKinnon, M., and Weinschenk, C. Materials and Products Database - User Guide, Fire Safety Research Institute, UL Research Institutes. Columbia, MD 21045, 2023."

***
***

## Database Structure

## 01_Data/
Raw data generated from each apparatus are included here in plain-text format. The data is organized first by material, next by the short name of test apparatus used, and where applicable additional filtering by test settings.

Start measurement filenames with the exact material directory name followed by
an underscore. Keep specimen identifiers, orientations, test settings, dates and
replicate numbers. Record former material labels in `alternate names` in
`02_Scripts/Utilities/material_headers/<material>_header.json`. Keep instrument
metadata and control filenames such as `hf_list.csv` unchanged.

### Test Apparatus and Data File Structure
- __Cone Calorimeter__ (Cone)
    + Data file structure includes the material, the short name for the apparatus, heat flux setting and scan/scalar, date of test, and replicate number. Scan is for the raw output data and scalar is for the initial conditions and high-level test parameters. 
        * Example: __MDF_Cone_HF25scalar_210323_R1__ stands for the first replicate of scalar data generated from a medium density fiber board test in cone calorimeter exposed to 25 kW/m<sup>2</sup> on March 23, 2021.
    + A _Cone_Notes.csv_ is generated for each material from the __plot_Cone_data.py__ script. For materials whose experiments deviated from typical behavior relevant pictures are included in the respective material directory.
- __Fourier Transform Infrared Spectrometer__ (FTIR)
    + The FTIR directory contains subdirectories for the Attenuated Total Reflectance method (ATR) and the Integrating Sphere (IS)
    + Data file structure for the ATR experiment files includes the material, the abbreviated name for the apparatus, date of test, and replicate number. 
        * Example: __MDF_ATR_210608_R5__ stands for the fifth replicate of data collected with the ATR accessory conducted on June 8, 2021.
    + Data file structure for the IS experiment files includes the material, the abbreviated name for the apparatus, the measurand, whether the test is a sample measurement or standard reference, date of test, and replicate number.
        * Example: __OSB_IS_REFLECT_MEAS_210623_R2__ stands for the second replicate conducted on oriented strand board to measure spectral reflection in the integrating sphere on June 23, 2021.
- __Heat Flow Meter__ (HFM)
    + Data file structure is the material, the abbreviated name for the apparatus, whether test was dry or wet, whether test was for thermal conductivity or heat capacity, date of test, and replicate number. Scan is for the raw output data and scalar is for the initial conditions and high-level test parameters. 
        * Example: __OSB_HFM_Dry_Conductivity_210315_R3.tst__ stands for the third replicate of the data generated from an oriented strand board test in the heat flow meter tested dry for thermal conductivity on March 15, 2021.
- __Micro-scale Combustion Calorimeter__ (MCC)
    + Data file structure is the material, the abbreviated name for the apparatus, the heating rate in Kelvin per minute, date of test, and replicate number. Additionally, the final mass of the sample after the test is included in a separate text file named with the appendix 'FINAL_MASS'. 
        * Example: __Polyester_Fabric_MCC_30K_min_210308_R1.csv__ stands for the first replicate of the data generated from a test on polyester fabric in the micro-scale combustion calorimeter tested with a heating rate of 30 Kelvin per minute on March 8, 2021.
- __Simultaneous Thermal Analyzer__ (STA)
    + Data file structure is the material, the abbreviated name for the apparatus, the atmosphere tested in, the heating rate in Kelvin per minute and data/meta, date of test, and replicate number. Data is for the raw output data and meta is for the initial conditions and high-level test parameters. 
        * Example: __Polyester_Batting_STA_N2_3KData_210215_R1.csv__ stands for the first replicate of the data generated from a polyester batting board test in the simultaneous thermal analyzer tested in nitrogen with a heating rate of 3 Kelvin per minute on March 15, 2021.
- This directory also includes representative photographs of the respective material.

### Additional Data Files
- __material.json__
    Each material has a json file that links the data stored in the repository and data and graphs produced by the accompanying scripts to the respective landing page for the material on the front-end website. The file also contains a brief description of the material and alternate names of the material to facilitate search.
- __Photos__
    Name the primary photo `<material>.jpg` (or `.JPG`) and its thumbnail
    `<material>600x400.jpg`. Use the same base name for a source PNG. Keep
    product or test identifiers after the material name on additional photos.
    The header's `image file` and `image 600x400 file` must match the primary
    filenames exactly, including case.

## 02_Scripts/
The apparatus-specific Python scripts analyze experimental data and plot derived quantities. They check for changes before processing each material.

- The __data.py__ script computes derived quantities, produces reduced data _.csv_ files, and produces _.pdf_ graphs in __03_Charts/Material/Apparatus__. 
    + Reduced data files are written to __01_Data/Material/Apparatus__ when the corresponding plots are regenerated.

- The __data_html.py__ script produces interactive _.html_ files that allow interactions such as hover, zoom, and pan and _.html_ tables of relevant processed data. Similar to the __data.py__ script, _.html_ graphs are output to __03_Charts/Material/Apparatus__ and can be opened in a web browser.

- From `02_Scripts`, use `run_all_data.bat` or `run_all_data.sh` for PDF plots and `run_all_data_html.bat` or `run_all_data_html.sh` for HTML plots. The runners continue through the script list and return a nonzero exit code if a script fails.
    + If there are issues executing the script, in particular the __.sh__ script, a change mode may be needed. In a command prompt type:
```
chmod +x run_all_data.sh OR chmod +x run_all_data_html.sh
```

### Incremental plotting

The first run of each plotter builds all eligible materials, even if older charts exist.
Later runs skip materials with unchanged inputs and complete outputs. The local
`02_Scripts/.plot_cache/` directory holds one Git-ignored JSON file per plotter.
It is separate from `Utilities/material_status.csv`, which records website availability.

- A new, renamed, removed or modified input triggers the affected material and apparatus only. The check uses file paths, sizes and modification times, not a full read of the raw measurements. Generated charts and tables are not inputs to their own plotter.
- Editing a plotter rebuilds its materials, not the other output format. Editing a shared analysis module rebuilds its dependent plots. Figures retain the Git version from when they were generated; an unrelated commit does not trigger a rebuild.
- A missing or empty chart or table triggers regeneration. Only successful writes are recorded. If all measurements for a plot are removed, the scripts do not delete the old outputs.
- HFM conductivity and specific heat are checked separately. Only specific heat depends on the density CSVs. HFM needs a Wet or Dry filename field and a completed SI results table; superseded exports are excluded.

Pass `--force` to any plotter or runner to ignore previous results, for example
after replacing data while preserving both file sizes and timestamps, or after
updating plotting packages. From `02_Scripts`:

```powershell
.\run_all_data_html.bat --force
python plot_LFA_data.py --material ABS --force
```

The equivalent shell command is `sh run_all_data_html.sh --force`. Removing the
local `.plot_cache` directory also forces the next run of every plotter to rebuild.

On Windows, the STA plotters and website writer use extended-length filesystem
paths for STA tables and charts. Long material names do not need to be shortened;
the filenames and material-relative website links stay the same. If a Windows
file lock blocks a cache update, the plotter retries briefly, then reports the
error if the lock persists.

### Plotting dependencies

To successfully execute the Python scripts in this repository, several additional packages (outside of base Python) will need to be installed. One way to do this is through _pip_ with following commands:

```
pip install pandas              #used for data wrangling/processing
pip install numpy               #used for math analysis
pip install scipy               #used for stats analysis
pip install matplotlib          #used for plot styling and pdf plots
pip install plotly              #used for interactive html plots
pip install GitPython           #used for add repo hash to plots
pip install pybaselines         #used for melting analysis in STA
```

### LFA and DIL plots

Run these commands from the repository root to update materials with matching
data. Append `--material ABS` to limit a run to one material.

```powershell
python .\02_Scripts\plot_LFA_data.py
python .\02_Scripts\plot_LFA_data_html.py
python .\02_Scripts\plot_DIL_data.py
python .\02_Scripts\plot_DIL_data_html.py
```

Both pairs read `01_Data/<material>/<apparatus>/` and write PDF and interactive
HTML charts under `03_Charts/<material>/<apparatus>/`. They do not modify the
source CSVs. Use `--data-dir` and `--output-dir` to override the roots.

From `02_Scripts`, `run_all_data.bat` or `run_all_data.sh` includes both PDF
plotters. Run `run_all_data_html.bat` or `run_all_data_html.sh` before running
`python json_writer.py` from `02_Scripts/Utilities`. For materials with headers,
the writer links LFA graphs and tables as **thermal diffusivity** and DIL
relative-length-change graphs and tables as **thermal expansion**.

In the standard repository layout, each interactive chart has one table
with the same filename under `01_Data/<material>/<apparatus>/`. Variations
appear side by side in legend order, with a mean and sample SD column for
each. Rows cover the union of temperatures. Blank cells indicate no
observation; `N/A` means only one replicate contributed.

- **LFA:** Each material has one chart per format with a curve for each observed
  combination of preparation, orientation and specialization. Put the preparation
  after the full material folder name and before the orientation, e.g.
  `Red_Pine_with_Sap_Perpendicular_Standard_R13.csv` or
  `Laminated_Veneer_Lumber_with_Adhesive_Parallel_Standard_R7.csv`. Preparations
  need not be predefined keywords. Explicit `Parallel` and `Perpendicular`
  filename fields take precedence over instrument terms such as `Parallel_Grain`
  and `Normal_Grain`. Model and replicate suffixes do not create extra curves.
  Only Standard NETZSCH exports contribute `#Mean` rows,
  aligned to the nearest whole degree. Reduced MaP
  exports use their nominal setpoints. Shading represents ±2 sample standard
  deviations across replicates, not individual shots. The table is
  `<material>_Thermal_Diffusivity.html`. The plotter retires the old generated
  per-variation files when it replaces the list of links.
  Hover labels and tables round each positive replicate SD to one significant
  figure and the mean to the same decimal place (e.g. 0.150 and 0.003 mm²/s).
  For zero or unavailable SD, the mean retains up to five significant figures.
  Both chart formats use unrounded statistics for the curves and ±2 SD bands.
- **DIL:** Plots relative length change `dL/L0` (change in length divided by
  initial length) by preparation, direction, atmosphere and heating rate.
  For example, `<material>_with_Adhesive_Para_DIL_...` is separate from
  `<material>_Para_DIL_...`. Wood grain axes and binder-interface observations
  in `#REMARK` distinguish cuts even when their filename directions match. The scripts
  interpolate each dimensionless ratio to whole degrees within the measured
  range, then plot the replicate mean and ±2 SD without differentiating.
  Derived `mean_dL_Lo.csv` tables are excluded. Outputs are named
  `<material>_Relative_Length_Change.pdf` and `.html`. Use `--full-range` to
  include measurements after softening in separate `_Full_Range` charts and tables.

### HFM thermal conductivity

`plot_HFM_data_html.py` retains the Wet and Dry website entries. Each has
one graph and one table (`<material>_HFM_{Wet,Dry}_conductivity.html`).
Within each moisture state, preparations and orientations get separate
curves and side-by-side mean/SD pairs. For example, use
`Board_with_Resin_Perpendicular_HFM_Wet_Conductivity_260701_R1.tst`.
Sample and run numbers alone are not variations. Explicit heat-flow and
cut-location notes can distinguish specimens; a missing note is filled
only from consistent observations for that numbered specimen and moisture
state. `plot_HFM_data.py` uses the same groups in the combined PDF.
This does not change HFM specific heat or derived LFA conductivity.

### Specimen qualifiers

LFA, DIL and FTIR/IS emissivity plots separate replicates by filename qualifier
before averaging. Use underscore-separated fields such as `Char`, `Edge`, `Face`,
`Joint`, `Coated`, `Uncoated`, `Black` or `CAPAChar` followed by digits. Matching is
case-insensitive and excludes the material prefix. For example,
`Glued_Laminated_Timber_Edge_IS_S_260701_R1.dpt` contributes to the Edge curve,
not the Face or Joint curves. `PMMA_Black` identifies a black specimen under
`PMMA`, whereas `Black_PMMA` is a separate material directory.

Run `python plot_IS_emissivity_data_html.py` from `02_Scripts` to generate the
FTIR/IS charts and tables. Each group needs its own sample (`S`) and light-trap
(`T`) spectra. When a material has both base and qualified measurements, the
legend and table use the material name for the base group (e.g. `Douglas Fir`
alongside `Char`). Error bars require at least two spectra of each type.

### Apparent specific heat capacity from STA

Run `python plot_STA_data_html.py` from `02_Scripts`, then `python json_writer.py`
from `02_Scripts/Utilities`. For materials with headers, the writer links
`STA/N2/<material>_STA_Cp_10K_min.html` as **apparent specific heat capacity**
under `derived property`. This graph shows only the 10 K/min nitrogen runs
in J/(g K). The all-rate STA graph is not used as a fallback, and measured
HFM specific heat remains a separate property. Use `STA_cp` in
`test_description.json` for notes specific to this graph.

### Calculated density and thermal conductivity plots

The Windows batch runners `run_all_data.bat` (PDF) and `run_all_data_html.bat`
(HTML) run these plots after STA. They require Python 3.11+, the plotting dependencies above
and the current `fsri_map` library (STA observations, smoothing and density
readers). They use `FSRI_MAP_SRC` if set, otherwise the sibling `fsri_map\src`
or an installed `fsri_materials` package. To run just these plots from the repository root:

```powershell
python .\02_Scripts\plot_thermophysical_data.py
python .\02_Scripts\plot_thermophysical_data_html.py
```

Use `--material Glued_Laminated_Timber`, `--data-dir` or `--output-dir` as
for DIL. Outputs are `<material>_Density` and `<material>_Thermal_Conductivity`
in `03_Charts/<material>/Derived/`, separate from measured HFM charts.
After generating the HTML plots, run `python json_writer.py` from
`02_Scripts/Utilities`. For materials with headers, the writer links each
available graph under `derived property` in `material.json`, without requiring
a table. These entries do not replace the header density or measured HFM
conductivity. Use `Density` and `LFA_k` in `test_description.json` for
material-specific notes on the two derived graphs.

Each format caches successful materials separately in `02_Scripts/.plot_cache/`.
Unchanged materials are skipped before reading measurements. Changes to DIL,
STA data or metadata, LFA, reference density inputs or analysis code, and
missing or empty outputs trigger a rebuild. A density-only result is valid
when conductivity is unavailable. Pass `--force` to either plotter or Windows
batch runner to rebuild these plots regardless of the cache.

- Pair DIL and STA by specimen qualifier, gas and nominal heating rate. Use
  the common rate closest to 10 K/min, preferring nitrogen on ties. The LFA
  exports provide setpoints, not a verified ramp rate.
- If `<material>/DIL` is absent, check `<material>/<material>/DIL` instead.
  Skip a specimen group if a DIL filename and its material header both
  identify a different material in the database.
- `rho(T) = rho0 * (m/m0) / (V/V0)`. Prefer dry HFM density, then wet HFM,
  cone geometry, distinct LFA specimens, the material record (base only),
  then DIL mass and dimensions assuming cylinders. Use screened STA normalized
  mass on the measured overlap only. Re-reference each pre-softening DIL
  length to the latest starting whole degree, then average by physical axis.
  Multiply axial, radial and tangential ratios when available; with one
  transverse axis use it twice. Cube the length ratio for unoriented material.
  Skip incomplete directional sets. Wood remarks take priority over filenames.
- `k = 1e-6 * alpha [mm²/s] * rho [kg/m³] * Cp [J/(kg K)]`. Use exported
  LFA diffusivity without repeating the thickness correction. Screen individual
  values outside 0.001-10 mm²/s, average by orientation and specialization,
  and interpolate only between supported setpoints at most 100 °C apart.
  Use `sta_observations` automatic melting/decomposition baselines and
  source-segmented `smooth_apparent_cp` on each retained STA run. Keep the
  initial-mass Cp basis and the library's 10 °C startup exclusion. Never
  extrapolate or interpolate through unsupported Cp gaps.
- PDF and HTML plots smooth the mean and propagated SD separately for display
  only. A Gaussian filter (up to 2 °C standard deviation) operates within
  each continuous stretch of data. Gaps stay open. Hover for the smoothed
  values, original inputs and STA baseline use.
- Shading shows ±2 times the smoothed propagated SD, not measured conductivity scatter.
  First-order propagation assumes independent inputs, including STA mass and
  Cp, and requires replicate SDs for every factor. Negative conductivity means
  are omitted before smoothing. If only the lower band crosses zero, it stops
  at zero without changing the mean or upper band. The console reports both
  cases, provisional flashes, screened points and 60-150 °C median Cp outside
  0.5-4 J/(g K).

## 03_Charts
The material sub directories get generated upon executing of the plotting scripts. The sub directories are broken down by material and further by test apparatus.
