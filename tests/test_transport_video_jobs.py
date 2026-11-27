"""Post-training rendering dispatch; no GPU or encoder required."""

import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from crazyflow_experiments.cooperative_transport import train


class VideoJobs(unittest.TestCase):
    def jobs(self, out):
        return train.post_training_video_jobs(out, 3, 2026, 'gpu', 'follow')

    def test_final_and_best_use_distinct_files_and_same_episode_settings(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            (out/'best_policy.ckpt').touch()
            jobs = self.jobs(out)
            parsed = [dict(zip(j[::2], j[1::2])) for j in jobs]
            self.assertEqual(len(parsed), 2)
            for name, args in zip(('policy', 'best_policy'), parsed):
                self.assertEqual(args.pop('--checkpoint'), str(out/f'{name}.ckpt'))
                self.assertEqual(args.pop('--output'), str(out/f'{name}.mp4'))
            self.assertEqual(parsed[0], parsed[1])
            with patch.object(train, 'train', return_value=jobs), \
                 patch('crazyflow_experiments.cooperative_transport.video.main') as render, \
                 patch.object(train.jax, 'clear_caches'), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            self.assertEqual([c.args[0] for c in render.call_args_list], jobs)

    def test_missing_best_is_skipped_with_notice(self):
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()) as output:
            jobs = self.jobs(Path(temp))
        self.assertEqual(len(jobs), 1)
        self.assertIn('skipping best policy', output.getvalue())

    def test_final_failure_does_not_prevent_best_render(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            (out/'best_policy.ckpt').touch()
            jobs = self.jobs(out)
            with patch.object(train, 'train', return_value=jobs), \
                 patch('crazyflow_experiments.cooperative_transport.video.main',
                       side_effect=[RuntimeError('encoder failure'), None]) as render, \
                 patch.object(train.jax, 'clear_caches'), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ExceptionGroup) as raised:
                    train.main()
            self.assertEqual(render.call_count, 2)
            self.assertEqual(str(raised.exception.exceptions[0]), 'encoder failure')

    def test_no_render_jobs_for_disabled_or_incomplete_training(self):
        with patch.object(train, 'train', return_value=None), \
             patch('crazyflow_experiments.cooperative_transport.video.main') as render:
            train.main()
        render.assert_not_called()


if __name__ == '__main__':
    unittest.main()
