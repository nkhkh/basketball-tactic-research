import unittest
from copy import deepcopy
from collections import Counter
import torch

from src.data.alignment_single_object import single_object_records,joint_axis_records
from src.training.alignment_single_object import training_order,axis_accuracy


class JointAxisTests(unittest.TestCase):
    def test_replay_y_selection_and_donor_offsets(self):
        histories=[]
        for i in range(360):
            xy=[[[float(s),0.] for s in range(11)] for _ in range(10)]
            for s in range(11):
                xy[-1][s][0]+=[-2.,2.,0.][i%3]
                xy[-1][s][1]+=[-2.,2.,0.][(i//3)%3]
            histories.append({'sample_id':str(i),'game_id':'a','partition':'Training','input_xy':xy,'source':{}})
        old=single_object_records(histories,'Training',2)
        preserved=deepcopy(old)
        joint=joint_axis_records(histories,'Training',old,2)
        self.assertEqual(joint[:60],old)
        self.assertEqual(old,preserved)
        self.assertEqual(len({r['sample_id'] for r in joint}),120)
        self.assertEqual(Counter(r['kind'] for r in joint),{'x_direction':60,'y_direction':60})
        self.assertEqual(set(Counter((r['key'],r['target']) for r in joint).values()),{2})
        self.assertEqual(len({r['swap_index'] for r in joint}),120)
        for i,r in enumerate(joint):
            self.assertEqual(r['scene_index'],i)
            donor=joint[r['swap_index']]
            self.assertEqual(donor['question'],r['question'])
            self.assertNotEqual(donor['target'],r['target'])
        broken=deepcopy(old);broken[0]['input_xy'][0][0][0]+=1
        with self.assertRaises(ValueError):
            joint_axis_records(histories,'Training',broken,2)

    def test_joint_batches_and_axis_scoring(self):
        rows=[{'kind':k} for k in ('x_direction','y_direction') for _ in range(8)]
        order=training_order(rows,4,torch.Generator().manual_seed(42))
        self.assertEqual(sorted(order),list(range(16)))
        for start in range(0,16,4):
            self.assertEqual(Counter(rows[i]['kind'] for i in order[start:start+4]),{'x_direction':2,'y_direction':2})
        self.assertEqual(order,training_order(rows,4,torch.Generator().manual_seed(42)))
        scores=axis_accuracy(rows,[True]*8+[False]*8)
        self.assertEqual(scores['x_direction']['accuracy'],1.)
        self.assertEqual(scores['y_direction']['accuracy'],0.)
        with self.assertRaises(ValueError):
            training_order(rows,3,torch.Generator())


if __name__=='__main__':
    unittest.main()
