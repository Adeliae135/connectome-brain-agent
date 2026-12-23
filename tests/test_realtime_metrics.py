import unittest
from evaluation.realtime_metrics import realtime_metrics,edge_activity_metrics


class RealtimeMetricsTest(unittest.TestCase):
    def test_real_time_target(self):
        m=realtime_metrics(.3126,16,65536,.2)
        self.assertAlmostEqual(m["steps_per_second"],16/.3126)
        self.assertEqual(m["target_steps_per_second"],5000)
        self.assertAlmostEqual(m["required_speedup_to_realtime"],97.6875)
        self.assertAlmostEqual(m["realtime_fraction"],1/97.6875)

    def test_event_opportunity_not_speed(self):
        m=edge_activity_metrics(40,100,4,7,10)
        self.assertEqual(m["dense_edge_visits"],400)
        self.assertEqual(m["potential_outgoing_event_fraction"],.1)
        self.assertAlmostEqual(m["spike_fraction"],.175)

    def test_invalid(self):
        for seconds in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                realtime_metrics(seconds,16,65536,.2)
        with self.assertRaises(ValueError):
            edge_activity_metrics(401,100,4,7,10)


if __name__=="__main__":
    unittest.main()
