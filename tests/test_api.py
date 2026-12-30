import unittest

import app


class TestBusDelayAPI(unittest.TestCase):
    def sample_request(self):
        return app.TripRequest(
            num__distance_km=0.05,
            num__scheduled_mins=-0.43,
            num__dep_hour=-0.43,
            num__day_of_week=1.41,
            num__rain_mm=3.62,
            num__hist_speed_kmph=-0.62,
            cat__bus_type_express=0,
            cat__bus_type_sleeper=1,
            cat__bus_type_standard=0,
            cat__route_id_CHN_CBE=0,
            cat__route_id_MDU_CBE=0,
            cat__route_id_VPM_CBE=1,
        )

    def test_health(self):
        res = app.health()
        self.assertEqual(res["status"], "ok")
        self.assertIn("model", res)

    def test_predict_and_metrics(self):
        before = app.metrics()["total_predictions"]
        res = app.predict(self.sample_request())
        self.assertGreaterEqual(res["delayed_prob"], 0.0)
        self.assertLessEqual(res["delayed_prob"], 1.0)
        self.assertIn(res["prediction"], (0, 1))
        after = app.metrics()["total_predictions"]
        self.assertEqual(after, before + 1)


if __name__ == "__main__":
    unittest.main()
