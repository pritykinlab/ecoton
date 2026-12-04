import contextlib
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ecoton.cli import parse_args, run_workflow


class LibrarySizeCliTests(unittest.TestCase):
    def test_argument_defaults_and_validation(self):
        args = parse_args([])
        self.assertFalse(args.normalize_by_library_size)
        self.assertIsNone(args.library_size_genes)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["--library-size-genes", "A"])
            with self.assertRaises(SystemExit):
                parse_args(["--normalize-by-library-size", "--library-size-genes"])

    def test_gene_list_files_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "genes.csv"
            csv_path.write_text("gene,group\nA,one\nB,two\n")
            pickle_path = root / "genes.pickle"
            with pickle_path.open("wb") as f:
                pickle.dump(["A", "B"], f)

            for path in (csv_path, pickle_path):
                args = parse_args(["--normalize-by-library-size", "--library-size-genes", str(path)])
                self.assertEqual(args.library_size_genes, ["A", "B"])

            csv_path.write_text("A\nB\n")
            args = parse_args(["--normalize-by-library-size", "--library-size-genes", str(csv_path)])
            self.assertEqual(args.library_size_genes, ["A", "B"])

            csv_path.write_text("gene,group\nA\n")
            with self.assertRaisesRegex(ValueError, "row width"):
                parse_args(["--normalize-by-library-size", "--library-size-genes", str(csv_path)])
            csv_path.write_text("gene\n")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                parse_args(["--normalize-by-library-size", "--library-size-genes", str(csv_path)])
            with pickle_path.open("wb") as f:
                pickle.dump("A", f)
            with self.assertRaisesRegex(ValueError, "list of gene labels"):
                parse_args(["--normalize-by-library-size", "--library-size-genes", str(pickle_path)])
            with self.assertRaises(FileNotFoundError):
                parse_args(["--normalize-by-library-size", "--library-size-genes", str(root / "missing.csv")])
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(["--normalize-by-library-size", "--library-size-genes", str(csv_path), "A"])

    def test_workflow_normalizes_and_reuses_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcripts = pd.DataFrame(
                {
                    "x": [0, 0, 1, 1, 1],
                    "y": [0, 0, 0, 0, 0],
                    "gene": ["A", "B", "A", "B", "B"],
                }
            )
            transcripts_path = root / "transcripts.csv"
            transcripts.to_csv(transcripts_path, index=False)
            response_path = root / "response.pkl"
            with response_path.open("wb") as f:
                pickle.dump({"W_df": pd.DataFrame({"module": [1.0]}, index=["A"])}, f)

            def prepare(df, mode):
                df = df.assign(metatranscript_gene=True)
                return {
                    "transcripts": df,
                    "x_coord": "x",
                    "y_coord": "y",
                    "gene_name": "gene",
                }

            common = [
                "--transcripts-path", str(transcripts_path),
                "--transcripts-format", "csv",
                "--colocalization-response-pkl", str(response_path),
                "--output-dir", str(root / "output"),
                "--bin-size", "1",
                "--smoothing-radius", "0",
            ]
            stats_path = root / "stats.pkl"
            csv_path = root / "genes.csv"
            csv_path.write_text("gene,group\nB,selected\n")
            pickle_path = root / "genes.pkl"
            with pickle_path.open("wb") as f:
                pickle.dump(["B"], f)
            with patch("ecoton.compute_metatranscripts.prepare_transcripts", side_effect=prepare):
                raw, _ = run_workflow(parse_args(common + [
                    "--save-niche-normalization-pkl", str(stats_path),
                ]))
                all_genes, _ = run_workflow(parse_args(common + [
                    "--normalize-by-library-size",
                    "--save-niche-normalization-pkl", str(stats_path),
                ]))
                subset, _ = run_workflow(parse_args(common + [
                    "--normalize-by-library-size",
                    "--library-size-genes", str(csv_path),
                    "--save-niche-normalization-pkl", str(stats_path),
                ]))
                reused, _ = run_workflow(parse_args(common + [
                    "--normalize-by-library-size",
                    "--library-size-genes", str(pickle_path),
                    "--niche-normalization-pkl", str(stats_path),
                ]))
                with self.assertRaisesRegex(ValueError, "different library_size_genes"):
                    run_workflow(parse_args(common + [
                        "--normalize-by-library-size",
                        "--library-size-genes", "A",
                        "--niche-normalization-pkl", str(stats_path),
                    ]))

            self.assertAlmostEqual(raw["niche_normalization_stats"]["mean_g"][0], 1.0)
            self.assertAlmostEqual(all_genes["niche_normalization_stats"]["mean_g"][0], 5 / 12)
            self.assertAlmostEqual(subset["niche_normalization_stats"]["mean_g"][0], 0.75)
            np.testing.assert_array_equal(
                subset["niche_normalization_stats"]["library_size_genes"], ["B"]
            )
            np.testing.assert_allclose(subset["niche_maps"], reused["niche_maps"])

    def test_workflow_uses_unfiltered_genes_for_library_size(self):
        from ecoton.compute_metatranscripts import prepare_transcripts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcripts = pd.DataFrame({
                "feature_name": ["A", "A", "B", "B", "control"],
                "x_location": [0, 1, 2, 0, 0],
                "y_location": [0, 0, 0, 0, 0],
                "qv": [30, 30, 30, 10, 30],
                "codeword_category": [
                    "predesigned_gene", "predesigned_gene", "predesigned_gene",
                    "predesigned_gene", "negative_control",
                ],
            })
            transcripts_path = root / "transcripts.csv"
            transcripts.to_csv(transcripts_path, index=False)
            response_path = root / "response.pkl"
            with response_path.open("wb") as f:
                pickle.dump({"W_df": pd.DataFrame({"module": [1.0]}, index=["A"])}, f)

            def prepare(df, mode):
                return prepare_transcripts(
                    df, mode=mode, min_transcripts=2, transcript_threshold_factor=0.5
                )

            args = parse_args([
                "--transcripts-path", str(transcripts_path),
                "--transcripts-format", "csv",
                "--colocalization-response-pkl", str(response_path),
                "--output-dir", str(root / "output"),
                "--bin-size", "1",
                "--smoothing-radius", "0",
                "--normalize-by-library-size",
                "--save-niche-normalization-pkl", str(root / "stats.pkl"),
            ])
            with patch("ecoton.compute_metatranscripts.prepare_transcripts", side_effect=prepare):
                workflow, _ = run_workflow(args)
                args.normalize_by_library_size = False
                unnormalized, _ = run_workflow(args)
            self.assertEqual(workflow["results"]["transcripts"]["metatranscript_gene"].tolist(), [True, True, False])
            self.assertTrue(workflow["niche_map_uses_all_transcripts"])
            self.assertFalse(unnormalized["niche_map_uses_all_transcripts"])
            self.assertEqual(workflow["niche_maps"].shape, (1, 3, 1))
            self.assertEqual(unnormalized["niche_maps"].shape, (1, 2, 1))
            self.assertAlmostEqual(workflow["niche_normalization_stats"]["mean_g"][0], 2 / 3)
            self.assertAlmostEqual(unnormalized["niche_normalization_stats"]["mean_g"][0], 1)


if __name__ == "__main__":
    unittest.main()
