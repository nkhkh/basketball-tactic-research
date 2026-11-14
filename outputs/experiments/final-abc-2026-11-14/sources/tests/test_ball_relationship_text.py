"""Check coordinate target semantics, displayed evidence and split isolation."""
import copy
from pathlib import Path
import unittest

from src.evaluation.ball_relationship_text import facts, label, nearer, prompt, select
from src.evaluation.ball_relationship_reader import prepare, role, text

ROOT=Path(__file__).resolve().parents[1]

class BallTextTests(unittest.TestCase):
    def test_explicit_ambiguity_bands(self):
        self.assertEqual([label(v) for v in (-1.01,-1.,-.51,-.5,0,.5,.51,1.,1.01)],
                         ['negative',None,None,'unchanged','unchanged','unchanged',None,None,'positive'])
        self.assertEqual(nearer(2,4),'first')
        self.assertEqual(nearer(4,2),'second')
        self.assertEqual(nearer(2,2.5),'tie')
        self.assertIsNone(nearer(2,3))

    def test_observed_only_and_two_player_scope(self):
        xy=[[[0.,0.] for _ in range(11)] for _ in range(10)]
        xy[0][0]=[2.,0.];xy[0][1]=[8.,0.]
        xy[-1][0]=[9.,0.];xy[-1][1]=[1.,0.]
        target,evidence,options=facts(xy,'temporal_proximity',[0,1])
        self.assertEqual(target,'A1 A2')
        self.assertEqual(evidence,{'start_distances':[2.,8.],'end_distances':[9.,1.]})
        changed=copy.deepcopy(xy)
        changed[4][0]=[999.,999.] # Interior changes cannot change endpoint targets.
        self.assertEqual(facts(changed,'temporal_proximity',[0,1]),(target,evidence,options))
        self.assertEqual(facts(xy,'relative_proximity',[0,1])[0],'A2')
        self.assertEqual(facts(xy,'distance_change',[0,10])[0],'farther')
        self.assertEqual(facts(xy,'distance_change',[1,10])[0],'closer')

    def test_real_selection_and_display_rounding(self):
        cases,_,_=select(ROOT)
        self.assertEqual(len(cases),216)
        self.assertEqual(len({c['sample_id'] for c in cases}),216)
        self.assertEqual({c['partition'] for c in cases},{'Training'})
        for c in cases:
            self.assertEqual(facts(c['input_xy'],c['family'],c['objects'],c['axis'])[0],c['target'])
            e=c['evidence']; rnd=lambda v:float(f'{v:.6f}')
            if c['family'] in ('distance_change','ball_direction'):
                actual=label(rnd(e['end'])-rnd(e['start']))
                expected=['negative','positive','unchanged'][role(c)]
            else:
                outcomes=[]
                for key in ('start_distances','end_distances'):
                    outcomes.append(nearer(*map(rnd,e[key])))
                if c['family']=='relative_proximity':
                    actual=outcomes[1];expected=['first','second','tie'][role(c)]
                else:
                    actual=tuple(outcomes);expected=[('first','first'),('first','second'),('second','first'),('second','second')][role(c)]
            self.assertEqual(actual,expected)
            for style in ('direct_words','structured_words','choice_letters'):
                p,t=prompt(c,style)
                self.assertTrue(p and t)

    def test_fresh_confirmation_and_letter_meaning(self):
        screen,fresh,_=prepare(ROOT)
        prior,_,_=select(ROOT)
        self.assertEqual((len(screen),len(fresh)),(48,108))
        self.assertFalse({c['sample_id'] for c in prior}&{c['sample_id'] for c in fresh})
        for c in screen+fresh:
            for style in ('plain','compact_code','difference_code'):
                p,t=text(c,style)
                self.assertEqual(t,c['target'] if style=='plain' else chr(65+role(c)))
                self.assertTrue('start' in p.lower() or 'end' in p.lower())


class AnswerMeaningTests(unittest.TestCase):
    def test_paraphrases_and_contradictions(self):
        from src.evaluation.ball_relationship_semantics import correct,meaning
        case={'family':'distance_change','options':['closer','farther','unchanged'],'target':'closer'}
        self.assertTrue(correct({'generated':'A: closer.','expected_output':'A'},case))
        self.assertTrue(correct({'generated':'The answer is nearer.','expected_output':'closer'},case))
        self.assertFalse(correct({'generated':'A: farther','expected_output':'A'},case))
        self.assertFalse(correct({'generated':'B: closer','expected_output':'A'},case))
        self.assertIsNone(meaning('not closer','distance_change',case['options']))
        self.assertEqual(meaning('Start A1; end A2.','temporal_proximity',['A1 A1','A1 A2','A2 A1','A2 A2']),'A1 A2')
        self.assertIsNone(meaning('A1 or A2','temporal_proximity',['A1 A2']))


if __name__=='__main__': unittest.main()
