import unittest

from src.evaluation.temporal_team_wording_score import score


class WordingScoreTests(unittest.TestCase):
    def case(self):
        answer=('Earlier: The distance from the Ball to the offensive team centre increases. '
                'Middle: The distance from the Ball to the offensive team centre stays approximately unchanged. '
                'Later: The distance from the Ball to the offensive team centre decreases.')
        return {'module':'G3','family':'ball_offense_sequence','answer':answer,
                'claims':[{'window':w,'quantity':'ball_offense_distance','target':v}
                          for w,v in zip(['Earlier','Middle','Later'],['increases','unchanged','decreases'])]}

    def test_correct_paraphrase_without_exact_match(self):
        c=self.case();a=('Earlier: Ball distance to the offensive centroid becomes larger. '
                         'Middle: Ball distance to the offensive centroid remains the same. '
                         'Later: Ball distance to the offensive centroid becomes smaller.')
        r=score(a,c);self.assertTrue(r['all_facts_correct']);self.assertFalse(r['strict_canonical_correct'])

    def test_role_order_and_conflicting_facts_rejected(self):
        c=self.case()
        for a in [c['answer'].replace('offensive','defensive'),
                  c['answer'].replace('Earlier:','TEMP:').replace('Later:','Earlier:').replace('TEMP:','Later:'),
                  c['answer'].replace('centre increases','centre increases and decreases')]:
            self.assertFalse(score(a,c)['all_facts_correct'])
        self.assertFalse(score(c['answer'],c,hit_cap=True)['all_facts_correct'])

    def test_axes_not_interchanged(self):
        c={'module':'G3','family':'ball_motion','answer':'unused',
           'claims':[{'window':w,'quantity':'ball_'+a,'target':v} for w in ['Earlier','Middle','Later']
                     for a,v in [('x','negative'),('y','positive')]]}
        good=' '.join(w+': The Ball moves in the negative x direction; The Ball moves in the positive y direction.'
                      for w in ['Earlier','Middle','Later'])
        self.assertTrue(score(good,c)['all_facts_correct'])
        self.assertFalse(score(good.replace('negative x','negative y'),c)['all_facts_correct'])

    def test_basic_conflict_rejected(self):
        c={'module':'G1','family':'ball_x','answer':'negative','claims':[{'window':'Earlier','quantity':'ball_x','target':'negative'}]}
        self.assertTrue(score('decreases',c)['all_facts_correct'])
        self.assertFalse(score('negative or positive',c)['all_facts_correct'])


if __name__=='__main__':unittest.main()
