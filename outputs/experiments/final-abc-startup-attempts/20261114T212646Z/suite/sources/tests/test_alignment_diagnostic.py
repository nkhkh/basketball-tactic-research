import unittest
import torch

from src.evaluation.alignment_diagnostic import question_features, fit_readout, metrics, run


class FactReadoutTests(unittest.TestCase):
    def test_question_binding_and_coordinate_features(self):
        xy=[[[float(i),float(t)] for i in range(11)] for t in range(10)]
        rows=[{'kind':'y_direction','objects':[4],'input_xy':xy,'options':['negative','positive','unchanged'],'target':'positive'},
              {'kind':'separation','objects':[0,5],'input_xy':xy,'options':['closer','farther','unchanged'],'target':'unchanged'}]
        features=torch.arange(1*11*3).view(1,11,3).expand(2,-1,-1).float()
        x,y,_=question_features(rows,features,'y_direction','context')
        self.assertEqual(x.tolist(),[[12.,13.,14.]])
        self.assertEqual(y.tolist(),[1])
        x,y,_=question_features(rows,features,'separation','coordinate')
        self.assertEqual(x.tolist(),[[5.]*10])
        self.assertEqual(y.tolist(),[2])
        x,_,_=question_features(rows,features,'separation','context')
        self.assertEqual(x.shape,(1,6))

    def test_fit_uses_training_only_and_known_answer(self):
        x=torch.tensor([[-3.],[-2.],[-.1],[.1],[2.],[3.]],dtype=torch.float64)
        y=torch.tensor([0,0,2,2,1,1])
        config={'linear':{'max_iterations':100,'l2':.01,'tolerance_grad':1e-6,'tolerance_change':1e-9}}
        _,pred,state,_=fit_readout(x,y,x,'linear',config,42)
        _,_,other,_=fit_readout(x,y,x+100,'linear',config,42)
        self.assertTrue(torch.equal(pred,y))
        for key,value in state['model_state'].items():
            self.assertTrue(torch.equal(value,other['model_state'][key]))
        self.assertTrue(torch.equal(state['mean'],x.mean(0)))
        result=metrics(y,pred,[{'game_id':'a'} for _ in range(6)])
        self.assertEqual(result['correct'],6)
        with self.assertRaises(ValueError):
            run('/nonexistent',False)


if __name__=='__main__':
    unittest.main()
