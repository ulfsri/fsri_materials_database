"""LFA reporting and reduced-export checks."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import quote
from xml.etree import ElementTree

import plotly.graph_objects as go

import lfa_data
from plot_LFA_data_html import format_diffusivity, plot


class LFAReportingTests(unittest.TestCase):
    def test_preparations_are_separate_curves_and_columns_before_averaging(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "Red_Pine" / "LFA"
            folder.mkdir(parents=True)
            tests = []
            for i, (variant, orientation, value) in enumerate([
                ("Parallel", "Parallel_Grain", 0.46),
                ("Perpendicular", "Normal_Grain", 0.15),
                ("Perpendicular", "Normal_Grain", 0.17),
                ("with_Sap_Perpendicular", "Normal_Grain", 0.20),
                ("With_Sap_Perpendicular", "Normal_Grain", 0.22),
            ], 1):
                path = folder / f"Red_Pine_{variant}_Standard_R{i}.csv"
                path.write_text(f"#material,Red_Pine\n#orientation,{orientation}\n#shots_review,0\n"
                                f"setpoint_C,mean_diffusivity_mm2_s\n25,{value}\n")
                tests.append(lfa_data.read_test(path))

            with patch.object(go.Figure, "write_html", autospec=True) as save:
                rows = plot("Red_Pine", tests, "", "test", "chart.html")
            save.assert_called_once()
            curves = [trace for trace in save.call_args.args[0].data if trace.hovertemplate]
            labels = [trace.name for trace in curves]
            self.assertEqual(labels, ["Parallel", "Perpendicular", "Perpendicular, with Sap"])
            for trace, expected in zip(curves, [0.46, 0.16, 0.21]):
                self.assertAlmostEqual(trace.y[0], expected)

            target = folder / "Red_Pine_Thermal_Diffusivity.html"
            lfa_data.write_tables(rows, target)
            self.assertEqual(list(folder.glob("*.html")), [target])
            table = ElementTree.parse(target)
            self.assertEqual(table.getroot().tag, "table")
            self.assertEqual([c.text for c in table.findall("thead/tr/th[@colspan='2']")], labels)
            self.assertEqual([c.text for c in table.findall("tbody/tr/td")],
                             ["25", "0.46", "N/A", "0.16", "0.01", "0.21", "0.01"])

    def test_sparse_temperatures_align_and_only_old_generated_pages_are_removed(self):
        tests = [lfa_data.Test("A & B", False, {100: 0.1, 25: 0.2}), lfa_data.Test("A/B", False, {50: 0.3})]
        with TemporaryDirectory() as root, patch.object(go.Figure, "write_html"):
            target = Path(root) / "Board #1_Thermal_Diffusivity.html"
            old = target.with_stem(target.stem + "_A_B")
            old.write_text(f'<section data-lfa-table="{quote(old.name)}">\n</section>')
            notes = target.with_stem(target.stem + "_Notes")
            notes.write_text("manual notes")
            rows = plot("Board #1", tests, "", "test", "chart.html")
            lfa_data.write_tables(rows, target)
            table = ElementTree.parse(target)
            self.assertEqual([c.text for c in table.findall("thead/tr/th[@colspan='2']")], ["A & B", "A/B"])
            self.assertEqual([[c.text for c in row] for row in table.findall("tbody/tr")], [
                ["25", "0.2", "N/A", None, None],
                ["50", None, None, "0.3", "N/A"],
                ["100", "0.1", "N/A", None, None],
            ])
            self.assertFalse(old.exists())
            self.assertEqual(notes.read_text(), "manual notes")

    def test_preparation_uses_the_full_material_prefix_not_a_list_of_keywords(self):
        material = "Laminated_Veneer_Lumber"
        folder = Path(material) / "LFA"
        adhesive = folder / f"{material}_with_Adhesive_Parallel_Standard_R7.csv"
        self.assertEqual(lfa_data.condition(adhesive, "Parallel", material="146_AWC_LVL"), "Parallel, with Adhesive")
        layered = folder / f"{material}_with_Parallel_Layers_Perpendicular_Standard_R8.csv"
        self.assertEqual(lfa_data.condition(layered, "Normal_Grain"), "Perpendicular, with Parallel Layers")
        dried = folder / f"{material}_Oven_Dried_120C_LFA_240711_Standard_R2.csv"
        self.assertEqual(lfa_data.condition(dried, "unspecified", "Sub_Melt"), "Oven Dried 120C, Sub Melt")
        base = folder / f"{material}_1_Standard.csv"
        tests = [lfa_data.Test(lfa_data.condition(p, "unspecified"), False, {25: 0.1}) for p in (base, dried)]
        self.assertEqual([s[0] for s in lfa_data.series(tests, material)],
                         ["Laminated Veneer Lumber", "Oven Dried 120C"])

    def test_rounded_sd_sets_the_last_reported_place(self):
        self.assertEqual(format_diffusivity(0.16334, 0.00975), ("0.16", "0.01"))
        self.assertEqual(format_diffusivity(0.123456, 0.000035), ("0.12346", "0.00004"))
        self.assertEqual(format_diffusivity(0.0225, 0.00354), ("0.023", "0.004"))

    def test_hover_and_table_keep_trailing_zeros_and_distinguish_missing_sd(self):
        tests = [
            lfa_data.Test("Edge", False, {25: 0.14799, 50: 0.057, 75: 0.0810380457}),
            lfa_data.Test("Edge", False, {25: 0.15199, 50: 0.057}),
        ]
        with patch.object(go.Figure, "write_html", autospec=True) as save:
            table = plot("Board", tests, "", "test", "chart.html")
        trace = save.call_args.args[0].data[-1]
        self.assertEqual(table.iloc[:, 2:].values.tolist(), [
            ["0.150", "0.003"], ["0.057", "0"], ["0.081038", "N/A"],
        ])
        self.assertEqual(list(trace.customdata[0]), ["0.150", "0.003 mm\u00b2/s"])
        self.assertEqual(trace.customdata[-1][1], "unavailable (one replicate)")
        self.assertAlmostEqual(trace.y[0], 0.14999)

    def test_malformed_first_field_requires_a_recognizable_metadata_block(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "Board.csv"
            data = ("bad label,Board,,\n#sample_name,Board_R1,,\n#orientation,Perpendicular\n"
                    "#shots_review,0\n##\nsetpoint_C,mean_diffusivity_mm2_s\n25,0.52544296\n")
            path.write_text(data)
            with redirect_stdout(StringIO()) as output:
                test = lfa_data.read_test(path)
            self.assertIn("WARNING: Board.csv:1", output.getvalue())
            self.assertEqual(test.condition, "Perpendicular")
            self.assertEqual(test.points, {25: 0.52544296})
            path.write_text(data.replace("#sample_name", "bad label"))
            with self.assertRaisesRegex(ValueError, "invalid LFA header"):
                lfa_data.read_test(path)


if __name__ == "__main__":
    unittest.main()
