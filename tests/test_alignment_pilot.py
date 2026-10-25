import unittest

from src.data.alignment_text import pilot_questions
from src.training.alignment import selected_windows, run_alignment_pilot


class AlignmentPilotTests(unittest.TestCase):
    def test_observed_motion_and_relationships(self):
        xy = [[[float(i), 0.] for i in range(11)] for _ in range(10)]
        xy[-1][0] = [-2., 0.]
        qa = pilot_questions(xy, 0)
        self.assertEqual(qa[0]['evidence']['path_feet'], 2.)
        self.assertIn('toward the attacking end', qa[0]['target'])
        self.assertEqual(qa[1]['fact'], 'farther apart')
        self.assertEqual(qa[2]['fact'], 'farther apart')

    def test_return_to_start_is_not_stationary(self):
        xy = [[[float(i), 0.] for i in range(11)] for _ in range(10)]
        xy[5][0] = [5., 0.]
        qa = pilot_questions(xy, 0)
        self.assertEqual(qa[0]['evidence']['path_feet'], 10.)
        self.assertIn('ended near its starting position', qa[0]['target'])
        xy[-1][6][0] += .5
        self.assertEqual(pilot_questions(xy, 0)[1]['fact'], 'roughly unchanged')

    def test_selection_and_opt_in(self):
        manifest = {'assignments': {'a': 'Training', 'b': 'Validation', 'c': 'Testing'},
                    'samples': [{'game_id': g, 'horizon': 10, 'start_frame': i} for g in 'abc' for i in range(20)]}
        rows = selected_windows(manifest, 'Training', 2)
        self.assertEqual([r['start_frame'] for r in rows], [6, 13])
        self.assertTrue(all(r['game_id'] == 'a' for r in rows))
        with self.assertRaises(ValueError):
            selected_windows(manifest, 'Testing', 2)
        with self.assertRaises(ValueError):
            run_alignment_pilot('/nonexistent', False)


if __name__ == '__main__':
    unittest.main()
