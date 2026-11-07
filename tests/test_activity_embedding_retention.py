"""Check diagnostic target invariance and probe/selection boundaries."""
import unittest
import torch
from src.evaluation.activity_embedding_retention import geometry_targets,kernels,predict_ridge
from src.evaluation.activity_embedding_retention_cv import game_cv_predict


class EmbeddingRetentionChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(8102)

    def test_geometry_targets_do_not_depend_on_player_slot_permutation(self):
        x=torch.randn(12,17,11,2)
        a,b=geometry_targets(x)
        c,d=geometry_targets(x[:,:,[3,1,4,0,2,7,5,9,6,8,10]])
        for name in a:torch.testing.assert_close(a[name],c[name])
        torch.testing.assert_close(b,d)

    def test_explicit_linear_target_can_be_recovered(self):
        train=torch.randn(40,5,dtype=torch.float64);val=torch.randn(10,5,dtype=torch.float64)
        weight=torch.randn(5,2,dtype=torch.float64);y=train@weight+3
        k,_,_,_=kernels(train,val)
        prediction,*_=predict_ridge(*k['linear'],y,1e-8)
        torch.testing.assert_close(prediction,val@weight+3,atol=2e-5,rtol=2e-5)

    def test_validation_values_cannot_choose_strength_or_fit_scaler(self):
        train=torch.randn(36,6);val=torch.randn(9,6)
        y=torch.cat([train[:,:2].double(),(torch.randn(36,5)>0).double()],1)
        folds=[torch.arange(36)%3==i for i in range(3)]
        a,_,sa=game_cv_predict(train,val,y,folds,[('geometry',2)])
        b,_,sb=game_cv_predict(train,val*100+500,y,folds,[('geometry',2)])
        for kernel in a:
            self.assertEqual(a[kernel]['selected_alpha'],b[kernel]['selected_alpha'])
            self.assertEqual(a[kernel]['Training_CV_standardized_MSE'],b[kernel]['Training_CV_standardized_MSE'])
        torch.testing.assert_close(sa['feature_mean'],sb['feature_mean'])
        torch.testing.assert_close(sa['feature_std'],sb['feature_std'])


if __name__=='__main__':unittest.main()
