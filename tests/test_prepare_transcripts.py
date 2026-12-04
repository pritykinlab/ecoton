import unittest

import numpy as np
import pandas as pd

from ecoton.compute_metatranscripts import ComputeMetatranscripts, prepare_transcripts


class PrepareTranscriptTests(unittest.TestCase):
    def test_preserves_quality_filtered_genes_before_count_filter(self):
        transcripts = pd.DataFrame({
            "feature_name": ["A", "A", "B", "B", "control"],
            "x_location": [0.123456789, 1., 2., 3., 4.],
            "y_location": [0., 0., 0., 0., 0.],
            "qv": [30, 30, 30, 10, 30],
            "codeword_category": [
                "predesigned_gene", "predesigned_gene", "predesigned_gene",
                "predesigned_gene", "negative_control",
            ],
            "extra": ["metadata"] * 5,
        })
        result = ComputeMetatranscripts(
            transcripts, mode="xenium_5k", min_transcripts=2,
            transcript_threshold_factor=0.5, adaptive_min_points=False, min_points=1,
        )
        preserved = result["transcripts"]
        self.assertEqual(preserved["metatranscript_gene"].tolist(), [True, True, False])
        self.assertEqual(result["metatranscripts"]["feature_name"].tolist(), ["A"])
        self.assertEqual(preserved["feature_name"].tolist(), ["A", "A", "B"])
        self.assertEqual(preserved["extra"].tolist(), ["metadata"] * 3)
        self.assertEqual(preserved["metatranscript_gene"].dtype, np.dtype("bool"))
        self.assertEqual(preserved["x_location"].dtype, transcripts["x_location"].dtype)
        self.assertEqual(preserved["x_location"].iloc[0], transcripts["x_location"].iloc[0])

    def test_cosmx_uses_same_scaled_coordinates(self):
        transcripts = pd.DataFrame({
            "target": ["A", "A", "B"],
            "x_global_px": [10, 20, 30],
            "y_global_px": [20, 30, 40],
            "x_global_um": [0., 0., 0.],
            "y_global_um": [0., 0., 0.],
        })
        result = prepare_transcripts(
            transcripts, mode="cosmx", min_transcripts=2, transcript_threshold_factor=0.5,
        )
        preserved = result["transcripts"]
        self.assertEqual(preserved["target"].tolist(), ["A", "A", "B"])
        self.assertEqual(preserved["metatranscript_gene"].tolist(), [True, True, False])
        np.testing.assert_allclose(preserved["x_global_um"], [1.8, 3.6, 5.4])

    def test_prefiltered_mode_needs_no_category_column(self):
        transcripts = pd.DataFrame({
            "target": ["A"], "x_global_px": [1], "y_global_px": [2],
        })
        result = prepare_transcripts(transcripts, mode="cosmx_prefiltered")
        self.assertEqual(result["transcripts"]["target"].tolist(), ["A"])
        self.assertEqual(result["transcripts"]["metatranscript_gene"].tolist(), [True])
        self.assertNotIn("metatranscript_gene", transcripts.columns)

    def test_nofilter_and_adaptive_counts_use_only_selected_genes(self):
        transcripts = pd.DataFrame({
            "feature_name": ["A", "A", "B"],
            "x_location": [0., 1., 2.],
            "y_location": [0., 0., 0.],
            "qv": [30, 30, 30],
            "codeword_category": ["predesigned_gene"] * 3,
        })
        result = ComputeMetatranscripts(
            transcripts, mode="xenium_5k", min_transcripts=2,
            transcript_threshold_factor=0.5, adaptive_min_points=True,
            min_points=3, global_low_count_threshold=3, low_count_min_points=2,
        )
        self.assertEqual(result["metatranscripts"]["n"].tolist(), [2])
        unfiltered = prepare_transcripts(transcripts, nofilter=True)
        self.assertTrue(unfiltered["transcripts"]["metatranscript_gene"].all())

    def test_merfish_preserves_existing_gene_filter_behavior(self):
        transcripts = pd.DataFrame({
            "gene": ["A", "B", "Blank"], "global_x": [0, 1, 2], "global_y": [0, 0, 0],
        })
        result = prepare_transcripts(transcripts, mode="merfish", min_transcripts=10)
        self.assertEqual(result["transcripts"]["gene"].tolist(), ["A", "B"])
        self.assertEqual(result["transcripts"]["metatranscript_gene"].tolist(), [True, True])


if __name__ == "__main__":
    unittest.main()
