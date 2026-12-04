import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import bin_statistics, cell_statistics


class StatisticsTranscriptTests(unittest.TestCase):
    def test_scripts_use_niche_map_transcripts(self):
        transcripts = pd.DataFrame({
            "gene": ["A", "B"],
            "x": [0., 10.],
            "y": [0., 0.],
            "cell_id": ["cell", "cell"],
            "metatranscript_gene": [True, False],
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workflow_path = root / "workflow.pkl"
            for all_transcripts in (False, True):
                workflow = {
                    "results": {
                        "transcripts": transcripts, "gene_name": "gene",
                        "x_coord": "x", "y_coord": "y",
                    },
                    "niche_maps": np.zeros((1, 2, 1)),
                    "niche_map_uses_all_transcripts": all_transcripts,
                }
                with workflow_path.open("wb") as f:
                    pickle.dump(workflow, f)
                for script in (bin_statistics, cell_statistics):
                    with patch("ecoton.bin_transcripts", side_effect=RuntimeError("stop")) as binning:
                        with self.assertRaisesRegex(RuntimeError, "stop"):
                            script.main([
                                "--workflow-pkl", str(workflow_path),
                                "--output-dir", str(root / "output"),
                            ])
                    self.assertEqual(
                        binning.call_args.args[0]["gene"].tolist(),
                        ["A", "B"] if all_transcripts else ["A"],
                    )

    def test_legacy_workflow_remains_readable(self):
        transcripts = pd.DataFrame({
            "gene": ["A"], "x": [0.], "y": [0.], "cell_id": ["cell"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "workflow.pkl"
            with path.open("wb") as f:
                pickle.dump({
                    "results": {
                        "filtered_transcripts": transcripts, "gene_name": "gene",
                        "x_coord": "x", "y_coord": "y",
                    },
                    "niche_maps": np.zeros((1, 1, 1)),
                }, f)
            for script in (bin_statistics, cell_statistics):
                with patch("ecoton.bin_transcripts", side_effect=RuntimeError("stop")) as binning:
                    with self.assertRaisesRegex(RuntimeError, "stop"):
                        script.main(["--workflow-pkl", str(path), "--output-dir", str(root / "out")])
                self.assertEqual(binning.call_args.args[0]["gene"].tolist(), ["A"])


if __name__ == "__main__":
    unittest.main()
