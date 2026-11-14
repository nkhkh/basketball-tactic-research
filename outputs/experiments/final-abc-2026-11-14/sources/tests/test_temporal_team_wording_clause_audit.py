import unittest

from src.evaluation.temporal_team_wording_controlled import evaluate
from src.evaluation.temporal_team_wording_controlled_report import clause_audit_text


class ClauseAuditTests(unittest.TestCase):
    def case(self):
        return {'module':'G3','claims':[{'window':w,'quantity':q,'target':v}
            for w in ['Earlier','Middle','Later'] for q,v in [('defense_x','positive'),('defense_spread','decreases')]]}

    def text(self):
        return ' '.join(w+': defensive team centre x coordinate increases, defensive team spread decreases.'
                        for w in ['Earlier','Middle','Later'])

    def test_separate_quantities_not_conflicting_values(self):
        c=self.case();text=self.text()
        self.assertFalse(evaluate(text,c,'short_sentences')['all_facts_correct'])
        self.assertTrue(evaluate(clause_audit_text(text),c,'short_sentences')['all_facts_correct'])

    def test_wrong_role_or_sign_still_rejected(self):
        c=self.case();text=self.text()
        for wrong in [text.replace('spread decreases','spread increases'),text.replace('defensive','offensive')]:
            self.assertFalse(evaluate(clause_audit_text(wrong),c,'short_sentences')['all_facts_correct'])


if __name__=='__main__':unittest.main()
