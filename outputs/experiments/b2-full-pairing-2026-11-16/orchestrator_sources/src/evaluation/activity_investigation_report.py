"""Verify and summarize saved Training/Validation investigation, without inference."""
import json
from pathlib import Path
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score


def run(root):
    folder=root/'outputs/classification/activity-v1-investigation-2026-10-25'
    saved=root/'outputs/checkpoints/classification/activity-v1-investigation-2026-10-25'
    source=root/'outputs/checkpoints/classification/activity-v1-2026-10-25'
    names=('saved_feature_diagnostics.json','readout_diagnostics.json','task_adaptation.json','scale_control.json','references.json','task_by_game.json')
    reports={name:json.loads((folder/name).read_text()) for name in names}
    for name,r in reports.items():
        if name not in ('references.json','task_by_game.json'):assert r['testing_accessed'] is False
    original=torch.load(source/'train_features.pt',map_location='cpu',weights_only=True)
    readouts=torch.load(saved/'readout_features.pt',map_location='cpu',weights_only=True)
    task=torch.load(saved/'task_adaptation.pt',map_location='cpu',weights_only=True)
    assert set(task['labels'])==set(readouts['labels'])=={'Training','Validation'}
    task_report=reports['task_adaptation.json'];assert file_hash(saved/'task_adaptation.pt')==task_report['artifact_sha256']
    assert file_hash(source/'classifiers.pt')==task_report['source_classifier_sha256']
    reconstructed=0
    for p in ('Training','Validation'):
        torch.testing.assert_close(readouts['features']['last_final'][p],original['features']['qwen_v1'][p],atol=0,rtol=0)
        assert torch.equal(task['labels'][p],original['labels'][p])
        for branch,feature,state in [('task_adapted',task['features'][p],task['head_state']),
            ('matched_frozen_control',original['features']['qwen_v1'][p],task['control_head_state'])]:
            prediction=torch.nn.functional.linear((feature-task['mean'])/task['std'],state['weight'],state['bias']).argmax(1)
            metric=score(task['labels'][p],prediction)
            for key,value in metric.items():assert value==task_report['results'][p][branch][key]
            reconstructed+=1
    mean_check_count=0
    for name,result in reports['saved_feature_diagnostics.json']['results'].items():
        cv=result['training_only_cross_validation'];folds=cv['folds']
        assert len({r['held_training_game'] for r in folds})==6
        for key,value in cv['equal_game_mean_balanced_accuracy'].items():
            expected=sum(r['balanced_accuracy'] for r in folds if r['l2']==float(key))/6
            assert expected==value;mean_check_count+=1
    manifest=json.loads((root/'outputs/alignment/alignment-v1-relationships-2026-10-25/alignment_v1_manifest.json').read_text())
    assert file_hash(root/manifest['projector_weights'])==manifest['projector_sha256']
    assert file_hash(root/manifest['encoder_path'])==manifest['encoder_sha256']
    readout=reports['readout_diagnostics.json'];cpu=reports['saved_feature_diagnostics.json'];scale=reports['scale_control.json']
    report={'status':'bounded_classification_investigation_complete','testing_evaluated':False,
        'source_review':'Official SensorLLM task stage trains projector plus head; NETS fine-tunes its movement backbone. Original frozen V1 test is more restricted.',
        'original_validation_balanced_accuracy':readout['results']['last_final']['Validation']['balanced_accuracy'],
        'training_cv_selected_validation':{n:r['selected_fit']['Validation']['balanced_accuracy'] for n,r in cpu['results'].items()},
        'readout_validation':{n:r['Validation']['balanced_accuracy'] for n,r in readout['results'].items()},
        'order_effect':readout['order_effect_using_unchanged_original_classifier']['Validation'],
        'scale_control':{'factor':scale['factor'],'Validation':scale['results']['Validation']},
        'task_adaptation':task_report['results'],'task_updates_per_branch':task_report['updates_per_branch'],
        'task_adaptation_by_validation_game':reports['task_by_game.json']['by_game']['Validation'],
        'verification':{'exact_original_feature_recomputation':True,'task_branch_metric_reconstructions':reconstructed,
            'training_cv_mean_checks':mean_check_count,'original_encoder_connector_classifier_artifacts_preserved':True,
            'new_inference_or_fitting_in_this_assembly':False},
        'report_sha256':{name:file_hash(folder/name) for name in names},
        'source_sha256':{name:file_hash(root/name) for name in ('src/evaluation/activity_diagnostics.py','src/evaluation/activity_readouts.py',
            'src/evaluation/activity_scale.py','src/training/activity_adaptation.py','configs/activity_investigation.json','configs/activity_task_diagnostic.json')},
        'assembler_sha256':file_hash(Path(__file__)),
        'scope':'Training565/Validation184, same previously used games, one task-adaptation seed and fixed8epochs, no independent confirmation, direct activity generation, replacement V1 or V2 alignment claim.'}
    (folder/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    r=run(Path(__file__).resolve().parents[2]);print(json.dumps({'status':r['status'],'task_adaptation':r['task_adaptation']},indent=2))
