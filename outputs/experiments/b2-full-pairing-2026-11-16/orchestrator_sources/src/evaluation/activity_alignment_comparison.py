"""Verify the saved aligned/task-only comparison without new inference or fitting."""
import json
from pathlib import Path
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.training.activity_no_alignment import fresh_connector,training_scaling


def handoff_auc(labels,scores):
    positive=scores[labels==1];negative=scores[labels==0]
    if not len(positive) or not len(negative):raise ValueError('Both classes required')
    difference=positive[:,None]-negative[None,:]
    return float(((difference>0).double()+.5*(difference==0).double()).mean())


def run(root):
    folder=root/'outputs/classification/activity-no-alignment-2026-10-25'
    saved=root/'outputs/checkpoints/classification/activity-no-alignment-2026-10-25'
    report=json.loads((folder/'results.json').read_text())
    protocol=report['protocol'];cfg=report['training_config']
    old=json.loads((root/protocol['comparison_report']).read_text())
    assert file_hash(root/protocol['comparison_report'])==report['comparison_report_sha256']
    assert file_hash(root/protocol['comparison_artifact'])==report['comparison_artifact_sha256']
    assert file_hash(saved/'initial.pt')==report['initial_artifact_sha256']
    assert file_hash(saved/'final.pt')==report['final_artifact_sha256']
    assert all(file_hash(root/p)==value for p,value in report['source_sha256'].items())
    assert cfg==old['config']
    assert file_hash(root/'src/training/activity_adaptation.py')==old['source_sha256']
    initial=torch.load(saved/'initial.pt',map_location='cpu',weights_only=True)
    final=torch.load(saved/'final.pt',map_location='cpu',weights_only=True)
    aligned=torch.load(root/protocol['comparison_artifact'],map_location='cpu',weights_only=True)
    data=torch.load(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt',map_location='cpu',weights_only=True)
    assert set(final['labels'])=={'Training','Validation'}
    recreated=fresh_connector(1024,{'input_dim':96,'hidden_dim':512},protocol['connector_seed'])
    for key,value in recreated.state_dict().items():
        torch.testing.assert_close(value,initial['projector_state'][key],atol=0,rtol=0)
    for key,value in initial['head_state'].items():
        torch.testing.assert_close(value,aligned['initial_head_state'][key],atol=0,rtol=0)
    for branch,feature,mean,std in [('task_only',data['features']['qwen_random_connector']['Training'],initial['mean'],initial['std']),
        ('aligned',data['features']['qwen_v1']['Training'],aligned['mean'],aligned['std'])]:
        expected_mean,expected_std=training_scaling(feature)
        torch.testing.assert_close(mean,expected_mean,atol=0,rtol=0)
        torch.testing.assert_close(std,expected_std,atol=0,rtol=0)
    generator=torch.Generator().manual_seed(cfg['seed'])
    for order in final['batch_orders']:
        assert order==torch.randperm(565,generator=generator).tolist()
        assert sorted(order)==list(range(565))
    assert len(final['batch_orders'])==cfg['epochs']==8 and report['updates']==old['updates_per_branch']==568
    metrics,paired,by_game={},{},{}
    for p in ('Training','Validation'):
        assert torch.equal(final['labels'][p],aligned['labels'][p])
        truth=final['labels'][p]
        logits=nn.functional.linear((final['features'][p]-final['mean'])/final['std'],final['head_state']['weight'],final['head_state']['bias'])
        actual=score(truth,logits.argmax(1))
        for key,value in actual.items():assert value==report['results'][p][key]
        old_logits=nn.functional.linear((aligned['features'][p]-aligned['mean'])/aligned['std'],aligned['head_state']['weight'],aligned['head_state']['bias'])
        old_actual=score(truth,old_logits.argmax(1))
        assert old_actual==old['results'][p]['task_adapted']
        actual['handoff_roc_auc']=handoff_auc(truth,logits[:,1]-logits[:,0])
        old_actual['handoff_roc_auc']=handoff_auc(truth,old_logits[:,1]-old_logits[:,0])
        a=old_logits.argmax(1)==truth;b=logits.argmax(1)==truth
        reconstructed={'aligned_only_correct':int((a&~b).sum()),'unaligned_only_correct':int((~a&b).sum()),
            'both_correct':int((a&b).sum()),'both_wrong':int((~a&~b).sum())}
        assert reconstructed==report['paired_outcomes'][p]
        paired[p]=reconstructed
        metrics[p]={'aligned':old_actual,'task_only':actual,
            'aligned_minus_task_only_balanced_accuracy_pp':100*(old_actual['balanced_accuracy']-actual['balanced_accuracy'])}
        by_game[p]={}
        for game in sorted({r['game_id'] for r in final['selections'][p]}):
            mask=torch.tensor([r['game_id']==game for r in final['selections'][p]])
            one=score(truth[mask],old_logits.argmax(1)[mask]);two=score(truth[mask],logits.argmax(1)[mask])
            assert two==report['results'][p]['by_game'][game]
            by_game[p][game]={'aligned':one,'task_only':two,
                'aligned_minus_task_only_balanced_accuracy_pp':100*(one['balanced_accuracy']-two['balanced_accuracy'])}
    summary={'status':'first_alignment_usefulness_control_complete','metrics':metrics,'paired_outcomes':paired,'by_game':by_game,
        'verification':{'same_trained_movement_encoder_and_frozen_Qwen':True,'same_random_initial_head':True,
            'fresh_connector_recreated_exactly':True,'same_activity_training_configuration':True,
            'same_scaling_rule_fit_to_each_branch_Training_only':True,'all8batch_orders_replay_expected_rule':True,
            'all565Training_examples_used_each_epoch':True,'final_epoch8_only':True,'four_saved_branch_metric_reconstructions':True,
            'testing_accessed':False,'no_new_inference_or_training_in_assembly':True},
        'source_report_sha256':file_hash(folder/'results.json'),'aligned_report_sha256':report['comparison_report_sha256'],
        'assembler_sha256':file_hash(Path(__file__)),
        'interpretation_scope':'One seed, same fixed8epoch activity budget, sixTraining/twoValidationgames. A score difference assesses prior alignment under this schedule; not proof across seeds, final convergence, direct LLM activity generation or unseen-game generality. Testing untouched.'}
    (folder/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__=='__main__':
    report=run(Path(__file__).resolve().parents[2]);print(json.dumps(report['metrics'],indent=2))
