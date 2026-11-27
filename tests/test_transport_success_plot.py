import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from crazyflow_experiments.cooperative_transport.plot_success import read_evaluations, plot_success


class SuccessPlotContracts(unittest.TestCase):
    def test_order_deduplication_resume_and_full_goal_filter(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            reports = {'run_status.json': {'initial_transitions': 50},
                       'baseline.json': {'success_rate': .1},
                       'evaluation_step100.json': {'success_rate': .2},
                       'evaluation_step75.json': {'success_rate': 1., 'evaluation_goal_fraction': 0.},
                       'evaluation.json': {'transitions': 100, 'success_rate': .3}}
            for name, value in reports.items():
                (run/name).write_text(json.dumps(value))
            points = read_evaluations(run)
            self.assertEqual([step for step, _ in points], [50, 100])
            self.assertEqual(points[-1][1]['success_rate'], .3)

    def test_final_only_plot_generates_png_and_pdf(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'evaluation.json').write_text(json.dumps(dict(transitions=100, success_rate=.75, episodes=32, seed=2026)))
            path = plot_success([run])
            self.assertEqual(path.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            self.assertTrue(path.with_suffix('.pdf').read_bytes().startswith(b'%PDF'))


if __name__ == '__main__':
    unittest.main()
