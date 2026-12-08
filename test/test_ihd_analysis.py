import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import ihd_analysis as analysis
from common.plots import plot_counts
from common.stats import quantitative_summary


class AnalysisHelperTests(unittest.TestCase):
    def test_build_features_adds_count_forms_and_interaction_without_mutation(self):
        frame = pd.DataFrame({
            "Gender": [0, 1],
            "Interventions": [2, 3],
            "Drugs": [0, 2],
            "Duration": [10, 20],
        })
        original = frame.copy(deep=True)

        features = analysis.build_features(
            frame,
            predictors=["Gender", "Interventions", "Drugs", "Duration"],
            count_predictors=["Interventions", "Drugs", "Duration"],
            interaction_term="Gender:Interventions",
        )

        self.assertEqual(features["Interventions_sq"].tolist(), [4, 9])
        self.assertAlmostEqual(features["Interventions_log1p"].iloc[0], np.log(3))
        self.assertEqual(features["Gender:Interventions"].tolist(), [0, 3])
        pd.testing.assert_frame_equal(frame, original)

    def test_candidate_hierarchy_rejects_orphan_and_duplicate_forms(self):
        predictors = ["Age", "Gender", "Interventions", "Drugs", "Duration"]
        counts = ["Interventions", "Drugs", "Duration"]

        self.assertTrue(analysis.candidate_terms_are_valid(
            ["Gender", "Interventions", "Gender:Interventions"],
            predictors,
            counts,
            "Gender:Interventions",
        ))
        self.assertFalse(analysis.candidate_terms_are_valid(
            ["Gender", "Interventions_sq"], predictors, counts,
            "Gender:Interventions",
        ))
        self.assertFalse(analysis.candidate_terms_are_valid(
            ["Gender", "Interventions", "Interventions_log1p"],
            predictors,
            counts,
            "Gender:Interventions",
        ))
        self.assertFalse(analysis.candidate_terms_are_valid(
            ["Gender", "Gender:Interventions"], predictors, counts,
            "Gender:Interventions",
        ))

    def test_candidate_generator_preserves_expected_search_size(self):
        candidates = list(analysis.candidate_model_terms(
            ["Age", "Gender", "ER_Visits", "Complications", "Comorbidities"],
            ["Interventions", "Drugs", "Duration"],
            (None, "linear", "log1p", "quadratic"),
            "Gender:Interventions",
        ))

        self.assertEqual(len(candidates), 2304)

    def test_compare_count_forms_returns_metrics_for_each_form(self):
        frame = pd.DataFrame({
            "Gender": [0, 1, 0, 1, 0, 1, 0, 1],
            "Interventions": [0, 1, 2, 3, 4, 5, 6, 8],
            "Drugs": [1, 2, 1, 3, 2, 4, 5, 3],
        })
        features = analysis.build_features(
            frame,
            ["Gender", "Interventions", "Drugs"],
            ["Interventions", "Drugs"],
            "Gender:Interventions",
        )
        response = np.array([1.2, 1.8, 2.4, 3.1, 3.5, 4.7, 5.2, 6.0])

        results = analysis.compare_count_forms(
            ["Gender", "Interventions", "Drugs"],
            ["Interventions", "Drugs"],
            ("linear", "log1p", "quadratic"),
            features,
            response,
        )

        self.assertEqual(len(results), 6)
        self.assertEqual(set(results["Form"]), {"linear", "log1p", "quadratic"})
        self.assertTrue(results["PRESS"].ge(0).all())
        self.assertTrue(results["AIC"].notna().all())
        self.assertTrue(results.loc[
            results["Form"].ne("quadratic"), "Added-square p"
        ].isna().all())

    def test_press_matches_explicit_leave_one_out_refits(self):
        response = np.array([1.2, 2.1, 1.7, 3.8, 2.6])
        features = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 5.0]})
        full_model = analysis.fit_ols_model(response, features, ["x"])
        squared_errors = []

        for index in range(len(response)):
            keep = np.arange(len(response)) != index
            model = analysis.fit_ols_model(
                response[keep], features.loc[keep], ["x"]
            )
            design = sm.add_constant(
                features.iloc[[index]][["x"]], has_constant="add"
            )
            prediction = model.predict(design).iloc[0]
            squared_errors.append((response[index] - prediction) ** 2)

        score = analysis.score_ols_candidate(["x"], features, response)
        expected_press = float(np.sum(squared_errors))
        self.assertAlmostEqual(score["PRESS"], expected_press, places=10)
        self.assertAlmostEqual(analysis.compute_press(full_model), expected_press, places=10)

    def test_rank_deficient_candidate_is_not_scored(self):
        features = pd.DataFrame({"x": [0.0, 1.0, 2.0], "x_copy": [0.0, 1.0, 2.0]})

        score = analysis.score_ols_candidate(
            ["x", "x_copy"], features, np.array([1.0, 2.0, 4.0])
        )

        self.assertIsNone(score)

    def test_facade_reexports_existing_project_helpers(self):
        self.assertIs(analysis.plot_counts, plot_counts)
        self.assertIs(analysis.quantitative_summary, quantitative_summary)


if __name__ == "__main__":
    unittest.main()
