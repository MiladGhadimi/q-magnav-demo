"""Check that the dashboard never scores future positions."""

import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from app import DemoConfig


class PlaybackTest(unittest.TestCase):
    def test_summary_tracks_slider(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
        app.run()
        self.assertFalse(app.exception)
        full = app.dataframe[0].value.copy()
        self.assertTrue(full["RMSE after spoof [m]"].notna().all())

        cfg = DemoConfig()
        start = int(cfg.n_steps * cfg.gps_spoof_start_pct)
        for step in (start - 1, start, cfg.n_steps - 1):
            slider = next(s for s in app.slider if s.label == "Time step")
            slider.set_value(step).run()
            self.assertFalse(app.exception)
            table = app.dataframe[0].value
            current = table["current error [m]"]
            post = table["RMSE after spoof [m]"]
            for card, error in zip(app.metric[1:], current):
                self.assertEqual(card.value, f"{error:,.1f} m")
            if step < start:
                self.assertTrue(post.isna().all())
            elif step == start:
                np.testing.assert_allclose(post, current)
            else:
                self.assertTrue(table.equals(full))
