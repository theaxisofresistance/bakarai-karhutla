import unittest

import numpy as np
import pandas as pd
import tensorflow as tf

from inference import FEATURES, prepare_input, predict, recursive_forecast


class IncrementModel:
    input_shape = (None, 2, 2, 26)

    def __call__(self, x, training=False):
        count = tf.math.expm1(x[:, -1, :, 0])
        return tf.stack([tf.zeros_like(count), 2 * count + 1], axis=-1)


class RecursiveForecastTests(unittest.TestCase):
    def setUp(self):
        self.grid = pd.DataFrame({'cell_id': ['a', 'b'],
                                  'lon_centre': [100., 101.], 'lat_centre': [0., 1.]})
        names = FEATURES + ['month_sin', 'month_cos'] + [f'{c}_missing' for c in FEATURES]
        self.prep = dict(window=2, feature_names=np.array(names), median=np.zeros(14),
                         mean=np.zeros(14), std=np.ones(14), threshold=.4)
        rows = []
        for month in pd.date_range('2025-11-01', periods=5, freq='MS'):
            for i, cell in self.grid.iterrows():
                rows.append({**cell.to_dict(), 'time': month,
                             **{name: 5. for name in FEATURES},
                             'fire_count_nh': 2. + i * 8 if month.year == 2025 else 999.})
        self.df = pd.DataFrame(rows)
        self.target = pd.Timestamp('2026-01-01')
        self.model = IncrementModel()

    def test_single_step_matches_existing_prediction(self):
        x, missing = prepare_input(self.df, self.prep, self.grid, self.target)
        expected = predict(self.model, x, self.grid, self.prep, self.target, missing)
        result, _ = recursive_forecast(self.model, self.df, self.grid, self.prep, self.target)
        pd.testing.assert_frame_equal(result.drop(columns='forecast_step'), expected)

    def test_feedback_persistence_and_no_future_leakage(self):
        result, history = recursive_forecast(self.model, self.df, self.grid, self.prep,
                                             self.target, 3)
        np.testing.assert_allclose(result.expected_hotspots, [3, 11, 4, 12, 5, 13], atol=1e-5)
        self.assertEqual(result.forecast_step.tolist(), [1, 1, 2, 2, 3, 3])
        self.assertEqual(result.forecast_month.unique().tolist(),
                         ['2026-01-01', '2026-02-01', '2026-03-01'])
        generated = history[history.time >= self.target]
        np.testing.assert_allclose(generated.fire_count_nh, result.expected_hotspots)
        np.testing.assert_allclose(generated.frp_sum_nh, 5.)
        np.testing.assert_allclose(generated.t2m, 5.)
        x, _ = prepare_input(history, self.prep, self.grid, pd.Timestamp('2026-03-01'))
        self.assertAlmostEqual(float(x[0, -1, 0, 12]), .5, places=6)
        self.assertEqual(self.df.fire_count_nh.iloc[-1], 999.)

    def test_missing_grid_keeps_coordinates_and_missing_flags(self):
        df = self.df[~((self.df.time == pd.Timestamp('2025-12-01')) & (self.df.cell_id == 'b'))]
        result, history = recursive_forecast(self.model, df, self.grid, self.prep, self.target, 3)
        self.assertEqual(len(result), 6)
        x, _ = prepare_input(history, self.prep, self.grid, pd.Timestamp('2026-03-01'))
        self.assertEqual(x[0, -1, 1, 16], 1.)  # t2m_missing
        self.assertTrue(np.isfinite(x).all())

    def test_missing_month_and_invalid_horizon(self):
        for horizon in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                recursive_forecast(self.model, self.df, self.grid, self.prep, self.target, horizon)
        with self.assertRaisesRegex(ValueError, 'Riwayat bulan'):
            recursive_forecast(self.model, self.df[self.df.time != pd.Timestamp('2025-12-01')],
                               self.grid, self.prep, self.target, 2)


if __name__ == '__main__':
    unittest.main()
