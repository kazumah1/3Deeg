import unittest

import numpy as np
import pandas as pd

from score_pairs import GROUP, score, summarize


class SurfacePairs(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(428)
        x = rng.normal(size=(64, 3)) * [1, 2, 3]
        y = x.copy()
        y[:, 0] += .5 * x[:, 1] ** 2
        self.clouds = np.stack([x, y])
        self.targets = np.repeat(self.clouds[:, None], 2, axis=1)
        self.objects = np.array(["first", "second"])
        self.manifest = pd.DataFrame([
            ["cat", "pair", "viewer", "obs", "seed", "second", 1],
            ["cat", "pair", "viewer", "obs", "seed", "first", 0],
        ], columns=[*GROUP, "object", "row"])

    def test_row_order_assignment_and_identical_comparator(self):
        result = score(self.manifest, self.objects, self.targets, self.clouds, self.clouds)
        self.assertTrue((result[result.condition == "own"].native == 0).all())
        report = summarize(result)
        self.assertTrue((report[report.reference == "swapped"].assignment == 1).all())
        self.assertTrue((report[report.reference == "baseline"].gain == 0).all())
        self.assertTrue(report.lower.isna().all())
        identical = score(self.manifest, self.objects, self.targets, self.clouds[[0, 0]])
        self.assertTrue((summarize(identical).assignment == .5).all())

    def test_pair_validation(self):
        invalid = self.manifest.copy()
        invalid.loc[0, "category"] = "different"
        with self.assertRaisesRegex(ValueError, "two distinct objects"):
            score(invalid, self.objects, self.targets, self.clouds)

    def test_input_swap_preserves_each_targets_noise(self):
        # A condition-insensitive generator can return different shapes for different noise.
        # Replacing its input leaves each target's prediction intact.
        donors = self.objects[::-1]
        rows = score(self.manifest, self.objects, self.targets, self.clouds,
                     swapped_inputs=self.clouds, donor_ids=donors)
        summary = summarize(rows).query("metric == 'native'").set_index("reference")
        self.assertGreater(summary.loc["swapped", "gain"], 0)
        self.assertEqual(summary.loc["swapped_input", "gain"], 0)
        self.assertTrue(np.isnan(summary.loc["swapped_input", "assignment"]))
        changed = rows[rows.condition == "swapped_input"].set_index("target")
        self.assertEqual(changed.at["first", "source"], "second")
        with self.assertRaisesRegex(ValueError, "donor ID"):
            score(self.manifest, self.objects, self.targets, self.clouds,
                  swapped_inputs=self.clouds, donor_ids=self.objects)
        with self.assertRaisesRegex(ValueError, "together"):
            score(self.manifest, self.objects, self.targets, self.clouds, swapped_inputs=self.clouds)

    def test_exchanging_input_archives_negates_absolute_gain(self):
        donors = self.objects[::-1]
        def gain(own, alternative):
            rows = score(self.manifest, self.objects, self.targets, own,
                         swapped_inputs=alternative, donor_ids=donors)
            return summarize(rows).query("metric == 'native' and reference == 'swapped_input'").gain.item()
        self.assertGreater(gain(self.clouds, self.clouds[::-1]), 0)
        self.assertAlmostEqual(gain(self.clouds, self.clouds[::-1]), -gain(self.clouds[::-1], self.clouds))

    def test_ignore_pose_and_principal_scale(self):
        changed = []
        for cloud in self.clouds:
            _, axes = np.linalg.eigh(np.cov(cloud.T))
            transformed = (cloud - cloud.mean(0)) @ axes @ np.diag([.7, 1.1, 2.3])
            changed.append(transformed[:, [2, 0, 1]] + [1, 3, 2])
        results = score(self.manifest, self.objects, self.targets, np.stack(changed))
        own = results[results.condition == "own"]
        self.assertTrue((own.standardized < 1e-20).all())
        self.assertTrue((own.native > 1).all())


if __name__ == "__main__":
    unittest.main()
