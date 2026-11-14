import unittest
from unittest.mock import patch
from collections import Counter

from src.data.alignment_balanced import question_specs, measured_fact, balanced_records
from src.training.alignment_balanced import run


class BalancedAlignmentTests(unittest.TestCase):
    def test_measured_boundaries_and_axes(self):
        xy = [[[float(i),0.] for i in range(11)] for _ in range(10)]
        x,y = question_specs()[:2]
        xy[-1][0][0] = -2.
        self.assertEqual(measured_fact(xy,x)[0],'toward')
        xy[-1][0][1] = 2.
        self.assertEqual(measured_fact(xy,y)[0],'positive')
        for delta,expected in [(0.5,'unchanged'),(-.5,'unchanged'),(.8,None),(1.,None),(1.01,'away')]:
            xy[-1][0][0] = delta
            self.assertEqual(measured_fact(xy,x)[0],expected)
        xy[-1][0] = [0.,0.]
        xy[-1][5][0] += 2.
        self.assertEqual(measured_fact(xy,question_specs()[22])[0],'farther')

    def test_balancing_distinct_scenes_and_opposite_swaps(self):
        histories=[]
        for g in ('a','b'):
            for i in range(18):
                xy=[[[0.,0.] for _ in range(11)] for _ in range(10)]
                xy[-1][0][0]=[-2.,2.,0.][i%3]
                histories.append({'sample_id':f'{g}:{i}','game_id':g,'partition':'Training','input_xy':xy,'source':{}})
        with patch('src.data.alignment_balanced.question_specs',return_value=question_specs()[:1]):
            rows=balanced_records(histories,'Training',3)
        self.assertEqual(Counter(r['target'] for r in rows),{'toward':3,'away':3,'unchanged':3})
        self.assertEqual(len({r['sample_id'] for r in rows}),9)
        for r in rows:
            other=rows[r['swap_index']]
            self.assertEqual(other['key'],r['key'])
            self.assertNotEqual(other['target'],r['target'])
        with self.assertRaises(ValueError):
            balanced_records(histories,'Testing',1)
        with self.assertRaises(ValueError):
            run('/nonexistent',False)


if __name__=='__main__':
    unittest.main()
