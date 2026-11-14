"""Export/verify deterministic low-label baseline heads; explicit CPU refits only."""
import argparse
import json
from pathlib import Path
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.activity_sequence import subset_indices
from src.evaluation.embedding_probe import score
from src.training.activity import fit_classifier,predict


def run(root,allow_refit=False):
    if not allow_refit:raise ValueError('Explicit --verify-baselines required')
    torch.set_num_threads(8)
    cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    path=saved/'label_efficiency/baseline_heads.pt'
    if path.exists():raise FileExistsError('Keep verified coefficients')
    report=json.loads((out/'label_efficiency/results.json').read_text())
    original=root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt'
    d=torch.load(original,weights_only=True,map_location='cpu')
    config=json.loads((root/'configs/activity_v1.json').read_text())['classifier'];heads={}
    for r in report['baselines']:
        ids=subset_indices(d['selections']['Training'],r['fraction'],r['subset_seed']);name=r['name']
        features=d['features']['geometry' if name=='geometry' else 'movement_nets_pool']
        state,history=fit_classifier(features['Training'][ids],d['labels']['Training'][ids],config)
        predictions={p:predict(state,x).argmax(1) for p,x in [('Training_selected',features['Training'][ids]),('Validation',features['Validation'])]}
        for p,y in [('Training_selected',d['labels']['Training'][ids]),('Validation',d['labels']['Validation'])]:
            assert score(y,predictions[p])==r['metrics'][p]
        key=f"{r['fraction']}-{r['subset_seed']}-{name}"
        heads[key]={'state':state,'indices':ids,'predictions':predictions,'final_gradient':history[-1]['max_abs_gradient']}
    torch.save({'heads':heads,'source_feature_sha256':file_hash(original),'source_report_sha256':file_hash(out/'label_efficiency/results.json')},path)
    verification={'status':'all18baseline_heads_independently_reproduced_and_exported','source_sha256':file_hash(Path(__file__)),
        'artifact_sha256':file_hash(path),'count':len(heads),'new_Testing_or_backbone_inference':False,
        'note':'Deterministic CPU head refits verify/export coefficients omitted from original baseline reports. These are duplicate verification fits, not18new independent experiments.'}
    (out/'label_efficiency/baseline_verification.json').write_text(json.dumps(verification,indent=2)+'\n');print(json.dumps(verification),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify-baselines',action='store_true');args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.verify_baselines)
