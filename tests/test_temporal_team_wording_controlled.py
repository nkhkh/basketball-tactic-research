import unittest

from src.evaluation.temporal_team_wording_controlled import canonical,evaluate,prompt


class ControlledWordingTests(unittest.TestCase):
    def case(self):
        return {'module':'G3','family':'ball_offense_sequence',
                'question':'Describe Ball-to-offense-centre distance changes in window order.',
                'claims':[{'window':w,'quantity':'ball_offense_distance','target':v,
                           'first':10.,'last':last,'delta':last-10.,'threshold':.5}
                          for w,v,last in [('Earlier','increases',12.),('Middle','unchanged',10.1),('Later','decreases',8.)]]}

    def test_equal_facts_different_renderings_and_role_errors(self):
        c=self.case()
        for form in ['compact','short_sentences','full_sentences']:
            a=canonical(c,form);self.assertTrue(evaluate(a,c,form)['all_facts_correct'])
            wrong=a.replace('offense','defense').replace('offensive','defensive')
            self.assertFalse(evaluate(wrong,c,form)['all_facts_correct'])
        self.assertNotEqual(canonical(c,'compact'),canonical(c,'short_sentences'))

    def test_partial_window_credit_separate_from_completion(self):
        c=self.case();text=canonical(c,'compact').split(' Later:')[0]
        result=evaluate(text,c,'compact',cap=True)
        self.assertFalse(result['windows_complete']);self.assertFalse(result['all_facts_correct'])
        self.assertGreater(result['claim_f1'],0);self.assertEqual(result['correct_claims'],2)

    def test_question_factor_holds_facts_and_format_fixed(self):
        c=self.case()
        for evidence in ['trend_cards','signed_changes','endpoints']:
            s1,u1=prompt(c,'direct','short_sentences',evidence)
            s2,u2=prompt(c,'explicit_comparison','short_sentences',evidence)
            self.assertEqual(s1,s2)
            self.assertEqual(u1.split('Observed facts:\n')[1],u2.split('Observed facts:\n')[1])
        _,u=prompt(c,'direct','short_sentences','trend_cards')
        self.assertIn('trend=up',u);self.assertNotIn('first=10.000000',u)

    def test_time_order_and_conflicting_values_rejected(self):
        c=self.case();a=canonical(c,'compact')
        wrong=a.replace('Earlier:','TEMP:').replace('Later:','Earlier:').replace('TEMP:','Later:')
        self.assertFalse(evaluate(wrong,c,'compact')['all_facts_correct'])
        conflict=a.replace('ball_offense_distance=increases','ball_offense_distance=increases; ball_offense_distance=decreases',1)
        self.assertFalse(evaluate(conflict,c,'compact')['all_facts_correct'])

    def test_source_trend_synonyms_are_semantic_not_format_failures(self):
        c=self.case();a=canonical(c,'compact').replace('increases','up').replace('decreases','down').replace('unchanged','steady')
        r=evaluate(a,c,'compact')
        self.assertTrue(r['all_facts_correct']);self.assertFalse(r['format_compliant']);self.assertFalse(r['usable_answer'])
        basic={'module':'G1','claims':[{'quantity':'ball_x','window':'Earlier','target':'negative'}]}
        self.assertTrue(evaluate('down',basic,'compact')['all_facts_correct'])
        self.assertFalse(evaluate('down',basic,'compact')['format_compliant'])
        rich=self.case();prose=canonical(rich,'short_sentences').replace('increases','up').replace('decreases','down').replace('unchanged','steady')
        self.assertTrue(evaluate(prose,rich,'short_sentences')['all_facts_correct'])


if __name__=='__main__':unittest.main()
