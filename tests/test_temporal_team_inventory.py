import unittest

from src.data.temporal_team import FAMILIES
from src.data.temporal_team_inventory import budget_subset


class InventoryBudgetTests(unittest.TestCase):
    def test_nested_budget_preserves_draft_and_excludes_reader_histories(self):
        full=[];prior=[];reserved=set()
        for module,families in FAMILIES.items():
            for family in families:
                for i in range(5):
                    sid=f'{family}:{i}'
                    q={'scene_id':sid,'qa_id':sid,'module':module,'family':family,
                       'pattern':str(i%3),'game_id':str(i%2)}
                    full.append(q)
                    if i==0:prior.append(q)
                    if i==1:reserved.add(sid)
        subset=budget_subset(full,prior,reserved,54)
        self.assertEqual(len(subset),54)
        self.assertTrue(all(q in subset for q in prior))
        self.assertFalse(reserved & {q['scene_id'] for q in subset})
        self.assertEqual(len({q['scene_id'] for q in subset}),54)
        for module in FAMILIES:self.assertEqual(sum(q['module']==module for q in subset),18)
        self.assertEqual(subset,budget_subset(full,prior,reserved,54))

    def test_budget_cannot_silently_drop_existing_questions(self):
        family=FAMILIES['G1'][0]
        prior=[{'scene_id':str(i),'family':family} for i in range(4)]
        with self.assertRaises(ValueError):budget_subset([],prior,set(),18)


if __name__=='__main__':unittest.main()
