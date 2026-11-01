import unittest
from copy import deepcopy
from src.evaluation.alignment_ball_stage_review import review_player_ball


class StageReviewTests(unittest.TestCase):
    def fixtures(self):
        def evaluation(new):
            return {method:{mode:{'by_family':{f:{'accuracy':(new if mode=='matched' else .333333333333)}
                for f in ('x_direction','y_direction','separation','ball_movement','player_ball')}}
                for mode in ('matched','zero','contrasting')} for method in ('choice','generation')}
        return evaluation(.34),evaluation(.5)

    def test_requires_retention_of_ball_as_well_as_players(self):
        before,after=self.fixtures()
        self.assertTrue(review_player_ball(before,after)['heuristics_pass'])
        after['generation']['matched']['by_family']['ball_movement']['accuracy']=.28
        self.assertFalse(review_player_ball(before,after)['heuristics_pass'])

    def test_new_gain_alone_is_insufficient_without_input_use(self):
        before,after=self.fixtures()
        after['choice']['zero']['by_family']['player_ball']['accuracy']=.49
        self.assertFalse(review_player_ball(before,after)['heuristics_pass'])

    def test_both_metrics_and_predeclared_high_initial_exception(self):
        before,after=self.fixtures()
        after['generation']['matched']['by_family']['player_ball']['accuracy']=.4
        self.assertFalse(review_player_ball(before,after)['heuristics_pass'])
        for method in ('choice','generation'):
            before[method]['matched']['by_family']['player_ball']['accuracy']=.95
            after[method]['matched']['by_family']['player_ball']['accuracy']=.93
        self.assertTrue(review_player_ball(before,after)['heuristics_pass'])

if __name__=='__main__':unittest.main()
