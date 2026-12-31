"""Numerical, incremental and website checks for thermophysical plots."""

import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import dil_data
import thermophysical_data as thermal
from incremental_plots import PlotCache
from lfa_data import Test as Flash


class IncrementalThermophysicalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "plot_thermophysical_data.py"
        self.script.touch()
        self.data = self.root / "01_Data"
        for name in ("Oak", "Pine"):
            folder = self.data / name
            (folder / "DIL").mkdir(parents=True)
            (folder / "DIL" / f"{name}_N2_10K_260403_R1.csv").touch()
            sta = folder / "STA" / "N2" / "10K_min"
            sta.mkdir(parents=True)
            (sta / f"{name}_STA_N2_10KData_260403_R1.csv").touch()
        (self.data / "Oak" / "LFA").mkdir()
        (self.data / "Oak" / "LFA" / "Oak_Standard_R1.csv").touch()

    def run_plots(self, *options, partial=False, extension="pdf"):
        processed = []

        def calculate(folder, *, errors):
            processed.append(folder.name)
            if partial:
                errors.append(ValueError("invalid conductivity data"))
            return {thermal.DENSITY: [1], thermal.CONDUCTIVITY: [1] if not partial and folder.name == "Oak" else []}

        def plot(material, quantity, curves, version, target):
            target.write_text(quantity)

        with (
            patch("sys.argv", [str(self.script), "--data-dir", str(self.data), *options]),
            patch("material_plots.getfile", return_value=self.script), patch.object(PlotCache, "version", "test"),
            patch.object(thermal, "calculate", calculate), redirect_stdout(StringIO()),
        ):
            thermal.run(plot, extension)
        return processed

    def test_only_changed_or_incomplete_materials_are_calculated(self):
        self.assertEqual(self.run_plots(), ["Oak", "Pine"])
        (self.data / "Oak" / "DIL" / "mean_dL_Lo.csv").touch()
        self.assertEqual(self.run_plots(), [])
        (self.data / "Pine" / "STA" / "N2" / "10K_min" / "Pine_STA_N2_10KMeta_260403_R1.csv").touch()
        self.assertEqual(self.run_plots(), ["Pine"])
        (self.root / "03_Charts" / "Oak" / "Derived" / "Oak_Thermal_Conductivity.pdf").unlink()
        self.assertEqual(self.run_plots(), ["Oak"])
        self.assertEqual(self.run_plots("--material", "Pine", "--force"), ["Pine"])

    def test_partial_refresh_does_not_cache_density_as_a_complete_result(self):
        self.run_plots()
        self.run_plots("--material", "Oak", "--force", partial=True)
        self.assertEqual(self.run_plots(), ["Oak"])
        self.assertEqual(self.run_plots(), [])

    def test_writer_links_derived_charts_separately_from_hfm_and_room_density(self):
        self.run_plots(extension="html")
        writer = Path(__file__).resolve().parent / "Utilities" / "json_writer.py"
        utilities = self.root / "02_Scripts" / "Utilities"
        headers = utilities / "material_headers"
        headers.mkdir(parents=True)
        for name in ("Oak", "Pine"):
            (headers / f"{name}_header.json").write_text('{\n\t"density": "600 kg/m3",\n')
        hfm = self.data / "Oak" / "HFM"
        hfm.mkdir()
        (hfm / "Oak_HFM_Wet_specific_heat.html").write_text("HFM table")
        (hfm / "Oak_HFM_Wet_conductivity.html").write_text("HFM table")
        for name in ("Oak", "Pine"):
            sta_charts = self.root / "03_Charts" / name / "STA" / "N2"
            sta_charts.mkdir(parents=True)
            (sta_charts / f"{name}_STA_Cp.html").write_text("All heating rates")
            if name == "Oak":
                (sta_charts / "Oak_STA_Cp_10K_min.html").write_text("10 K/min only")
            dil_charts = self.root / "03_Charts" / name / "DIL"
            dil_charts.mkdir()
            for suffix in ("", "_Full_Range"):
                filename = f"{name}_Relative_Length_Change{suffix}.html"
                (dil_charts / filename).write_text("DIL graph")
                if name == "Oak":
                    (self.data / name / "DIL" / filename).write_text("DIL table")
        (utilities / "material_status.csv").write_text("material,Full_JSON\nOak,False\nPine,False\n")
        (utilities / "test_description.csv").write_text("materials\nOak\nPine\n")
        (utilities / "test_description.json").write_text(json.dumps({
            "Oak": {"LFA": "Diffusivity only", "LFA_k": "<global_intro>Along grain",
                    "STA": "All heating rates", "STA_cp": "<global_intro>Dry sample"},
        }))
        config = (writer.parents[2] / "global.json").read_bytes()
        (self.root / "global.json").write_bytes(config)

        result = subprocess.run([sys.executable, "-B", str(writer)], cwd=utilities, capture_output=True, text=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Full json:", result.stdout)
        oak = json.loads((self.data / "Oak" / "material.json").read_bytes())
        pine = json.loads((self.data / "Pine" / "material.json").read_bytes())
        self.assertEqual(oak["density"], "600 kg/m3")
        heat, conductivity, expansion = oak["measured property"]
        self.assertEqual(heat["test name"], "specific heat")
        self.assertEqual(heat["nested tests"][0]["graph"], "HFM/Oak_HFM_Wet_specific_heat.html")
        self.assertEqual(conductivity["nested tests"][0]["graph"], "HFM/Oak_HFM_Wet_conductivity.html")
        self.assertEqual(expansion["test name"], "thermal expansion")
        self.assertEqual(expansion["nested tests"], [
            {"display name": "Relative Length Change", "graph": "DIL/Oak_Relative_Length_Change.html",
             "table": "DIL/Oak_Relative_Length_Change.html"},
            {"display name": "Relative Length Change (Full Range)",
             "graph": "DIL/Oak_Relative_Length_Change_Full_Range.html",
             "table": "DIL/Oak_Relative_Length_Change_Full_Range.html"},
        ])
        self.assertEqual(pine["measured property"], [])
        self.assertIn("missing table DIL/Pine_Relative_Length_Change_Full_Range.html", result.stdout)
        intro = {test["test name"]: test["test description"] for test in json.loads(config)["derived property"]}
        self.assertEqual(oak["derived property"], [
            {"test name": "density", "test description": "", "display name": "", "graph": "Derived/Oak_Density.html"},
            {"test name": "apparent specific heat capacity",
             "test description": intro["apparent specific heat capacity"] + "<br><br>Dry sample",
             "display name": "", "graph": "STA/N2/Oak_STA_Cp_10K_min.html"},
            {"test name": "thermal conductivity", "test description": intro["thermal conductivity"] + "<br><br>Along grain",
             "display name": "", "graph": "Derived/Oak_Thermal_Conductivity.html"},
        ])
        self.assertEqual([item["graph"] for item in pine["derived property"]], ["Derived/Pine_Density.html"])


class ThermophysicalTests(unittest.TestCase):
    def test_dil_separates_unlike_cuts_and_binder_preparations_with_the_same_filename_direction(self):
        path = Path("Wood_Beam") / "DIL" / "N2" / "10K_min" / "Wood_Beam_Para_DIL_N2_10KData_260701_R1.csv"
        self.assertEqual(dil_data.condition(path, "radial in tree, inluding the binder interface"),
                         "N2, 10 K/min, Parallel, radial, with binder")
        self.assertEqual(dil_data.condition(path, "radial in tree, not including the binder interface"),
                         "N2, 10 K/min, Parallel, radial, without binder")
        self.assertEqual(dil_data.condition(path, "tangential in tree, does not contain the binder interface"),
                         "N2, 10 K/min, Parallel, tangential, without binder")

    def test_dry_reference_excludes_other_materials_and_specimen_conditions(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "Wood"
            hfm = folder / "HFM"
            hfm.mkdir(parents=True)
            for name, density in [
                ("Wood_Density_Dry_R1", 620), ("Wood_Density_Dry_R2", 640),
                ("Wood_Density_Wet_R1", 680), ("Wood_Char_Density_Dry_R1", 200),
                ("Other_Wood_Density_Dry_R1", 900),
            ]:
                (hfm / f"{name}.csv").write_text(f",specimen\nSample Density [kg/m3],{density}\n")
            ref = thermal.room_density(folder, (), {}, [])
            self.assertEqual(ref.mean, 630)
            self.assertAlmostEqual(ref.sd, np.sqrt(200))
            self.assertEqual(thermal.room_density(folder, ("Char",), {}, []).mean, 200)

    def test_black_is_a_qualifier_for_pmma_but_not_black_pmma(self):
        with TemporaryDirectory() as root:
            for material, sample, density in (
                ("PMMA", "PMMA", 1180), ("PMMA", "PMMA_Black", 1190), ("Black_PMMA", "Black_PMMA", 1190),
            ):
                hfm = Path(root) / material / "HFM"
                hfm.mkdir(parents=True, exist_ok=True)
                (hfm / f"{sample}_Density_Dry_R1.csv").write_text(f",specimen\nSample Density [kg/m3],{density}\n")
            self.assertEqual(thermal.room_density(Path(root) / "PMMA", (), {}, []).mean, 1180)
            self.assertEqual(thermal.room_density(Path(root) / "PMMA", ("Black",), {}, []).mean, 1190)
            self.assertEqual(thermal.room_density(Path(root) / "Black_PMMA", (), {}, []).mean, 1190)

    def test_coated_in_material_name_does_not_mask_a_specimen_qualifier(self):
        material = "Weather_Resistant_Coated_OSB"
        folder = Path(material) / "STA" / "N2" / "10K_min"
        base = folder / f"{material}_STA_N2_10KData_250424_R1.csv"
        coated = folder / f"{material}_Coated_STA_N2_10KData_250424_R2.csv"
        groups = thermal.programs([base, coated])
        self.assertEqual(groups[(), "N2", 10], [base])
        self.assertEqual(groups[("Coated",), "N2", 10], [coated])

    def test_nested_dil_is_a_fallback_and_cannot_supply_another_material(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "LDPE"
            nested = folder / "LDPE" / "DIL" / "N2" / "10K_min" / "LDPE_DIL_N2_10KData_260403_R1.csv"
            nested.parent.mkdir(parents=True)
            nested.write_text("#MATERIAL:,LDPE\n##\nTemperature (deg C),dL/L0 (unitless)\n25,0\n26,0.001\n")
            self.assertEqual(thermal.dil_inputs(folder), [nested])
            headers = {nested: thermal.metadata(nested)}
            volume, _ = thermal.expansion(folder, headers)
            self.assertAlmostEqual(volume.at[26, "ratio"], 1.001**3)
            with self.assertRaisesRegex(ValueError, "identify LDPE, not HDPE"):
                thermal.expansion(Path(root) / "HDPE", headers)

            direct = folder / "DIL" / "LDPE_N2_10K_260403_R1.csv"
            direct.parent.mkdir()
            (direct.parent / "LDPE_Relative_Length_Change.html").touch()
            self.assertEqual(thermal.dil_inputs(folder), [nested])
            direct.touch()
            self.assertEqual(thermal.dil_inputs(folder), [direct])

    def test_referenced_lengths_and_mass_loss(self):
        axial = [pd.Series([0.01, 0.111], index=[30, 31])]
        radial = [pd.Series([0, -0.01, 0.188], index=[29, 30, 31])]
        tangential = [pd.Series([0, -0.1], index=[30, 31])]
        sta = SimpleNamespace(temperature_c=[30, 31, 32], normalized_mass=SimpleNamespace(
            mean=[1, 0.8, 0.7], standard_deviation=[0, 0.01, 0.01],
        ))
        for ramps, volume in [
            ({"isotropic": axial}, 1.1**3),
            ({"axial": axial, "radial": radial}, 1.1 * 1.2**2),
            ({"axial": axial, "radial": radial, "tangential": tangential}, 1.1 * 1.2 * 0.9),
        ]:
            with self.subTest(directions=list(ramps)):
                v, _ = thermal.volume_ratio(ramps)
                rho = thermal.density_curve(thermal.reference([950, 1050], "test"), v, sta)
                np.testing.assert_allclose(rho["mean"], [1000, 800 / volume])
                self.assertTrue(rho["sd"].isna().all())

    def test_wood_cut_uses_physical_direction_before_filename(self):
        path = Path("Glued_Laminated_Timber_Para_DIL_N2_10KData_260819_R4.csv")
        remark = "Grain close to perpendicular to sample surface (tangential in tree)"
        self.assertEqual(thermal.direction(path, {"#remark": remark}), "tangential")
        self.assertEqual(thermal.direction(path, {"#remark": "radiall in tree"}), "radial")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            thermal.volume_ratio({"radial": [pd.Series([0, 0.1])]})

    def test_conductivity_si_units_screening_and_gaps(self):
        grid = np.arange(24, 902)
        density = pd.DataFrame({"mean": 1000.0, "sd": 10.0}, index=grid)
        heat = pd.DataFrame({"cp": 2000.0, "cp_sd": 100.0}, index=grid)
        heat.loc[33:35, "cp"] = np.nan
        data, excluded = thermal.conductivity_curve(density, heat, [
            Flash("", False, {25: 0.1, 50: 0.4, 75: 25, 100: 0.7, 900: 0.9}),
            Flash("", False, {25: 0.3, 50: 11, 75: 12, 100: 0.7, 900: 1.0}),
        ])
        self.assertEqual(excluded, 3)
        np.testing.assert_allclose(data.loc[[25, 40, 50, 100, 900], "mean"], [0.4, 0.64, 0.8, 1.4, 1.9])
        self.assertAlmostEqual(data.at[25, "sd"], 0.4 * np.sqrt(0.01**2 + 0.05**2 + 0.5))
        self.assertTrue(np.isnan(data.at[50, "sd"]))
        for lo, hi in [(24, 24), (33, 35), (51, 99), (101, 899), (901, 901)]:
            self.assertTrue(data.loc[lo:hi, "mean"].isna().all())

    def test_display_smooths_mean_and_spread_without_bridging_gaps(self):
        data = pd.DataFrame({
            "mean": [10.0] * 13 + [np.nan, 100.0],
            "sd": [1.0] * 11 + [np.nan, 2.0, np.nan, 0.5],
        })
        data.loc[5] = [14.0, 3.0]
        raw = thermal.Curve("Wood", "", data)
        plotted, _, bands, isolated = next(thermal.series("Wood", thermal.DENSITY, [raw]))
        self.assertTrue(10 < plotted.data.at[5, "mean"] < 14)
        self.assertTrue(1 < plotted.data.at[5, "sd"] < 3)
        self.assertEqual(data.loc[5].tolist(), [14, 3])
        self.assertTrue(np.isnan(plotted.data.at[13, "mean"]))
        self.assertTrue(isolated.at[14])
        first, second, third = bands
        self.assertEqual(first[0], tuple(range(11)))
        self.assertAlmostEqual(first[2][5] - first[1][5], 4 * plotted.data.at[5, "sd"])
        self.assertEqual(second[0], (12,))
        self.assertAlmostEqual(second[2][0] - second[1][0], 8)
        self.assertEqual(third, ((14,), (99,), (101,)))

    def test_negative_conductivity_is_a_gap_but_only_the_lower_band_is_clipped(self):
        skipped = thermal.Curve("Bad", "", pd.DataFrame({"mean": [-1.0], "sd": [0.2]}))
        data = pd.DataFrame({"mean": [1.0, -3.0, 2.0, 2.0], "sd": [0.75, 0.1, 0.5, 0.5]})
        output = StringIO()
        with redirect_stdout(output):
            curves = list(thermal.series("Wood", thermal.CONDUCTIVITY, [skipped, thermal.Curve("Face", "", data)]))
        self.assertEqual(len(curves), 1)
        plotted, _, bands, isolated = curves[0]
        np.testing.assert_allclose(plotted.data["mean"], [1, np.nan, 2, 2])
        self.assertTrue(isolated.at[0])
        self.assertEqual(list(bands), [((0,), (0,), (2.5,)), ((2, 3), (1, 1), (3, 3))])
        self.assertIn("WARNING: Wood (Bad)", output.getvalue())
        self.assertIn("Wood (Face): omitted", output.getvalue())
        self.assertIn("Wood (Face): clipped", output.getvalue())


if __name__ == "__main__":
    unittest.main()
