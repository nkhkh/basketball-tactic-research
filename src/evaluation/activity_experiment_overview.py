"""Collect existing activity results, without fitting, inference or accessing Testing."""
import json
from pathlib import Path
from src.data.movement_pairs import file_hash


def run(root):
    base=root/'outputs/classification'
    rows=[];sources={}
    def read(name):
        p=base/name;sources[name]=file_hash(p)
        return json.loads(p.read_text())
    def add(name,trainable,metrics,protocol,group,source):
        # Only copy Training/Validation; no Testing data/model evaluation here.
        rows.append({'experiment':name,'trainable':trainable,'protocol':protocol,'group':group,
            'source':source,'Training':metrics['Training'],'Validation':metrics['Validation']})
    p='../training/embedding_probe_v2/report.json';d=read(p)
    for key in ('trained','geometry','random_42','random_7','random_123','shuffled_42','shuffled_7','shuffled_123'):
        m=d['results'][key]
        add('Early movement probe: '+key,'Classifier only',
            {'Training':m['training_against_fit_labels'],'Validation':m['validation']},
            'Frozen encoder or geometry, fixed probe fit; shuffled Training score uses permuted fit labels',
            'Earlier movement probes',p)
    p='activity-v1-2026-10-25/training_results.json';d=read(p)
    names={'qwen_v1':'V1 language features, head only','qwen_random_connector':'Random frozen MLP + Qwen',
        'movement_team_sum':'Frozen movement, two team sums','movement_nets_pool':'Frozen movement, team sums + ball',
        'projected_v1_team_sum':'V1 projected team sums, no Qwen','geometry':'Raw trajectory geometry',
        'qwen_v1_shuffled_labels':'V1 shuffled-label sanity control','majority':'Always predict picks'}
    for key,name in names.items():
        add(name,'Classifier only' if key!='majority' else 'None',d['results'][key],
            'Fixed L2 .01, LBFGS final fit; no Validation selection','Original baselines',p)
    p='activity-v1-investigation-2026-10-25/task_adaptation.json';d=read(p)
    for key,name,trained in [('matched_frozen_control','Matched frozen-V1 head control','Classifier'),
        ('task_adapted','V1 MLP + classifier adaptation','MLP + classifier')]:
        add(name,trained,{part:d['results'][part][key] for part in ('Training','Validation')},
            'Fixed final epoch 8, encoder/Qwen frozen','Matched 8-epoch experiment',p)
    p='activity-no-alignment-2026-10-25/results.json';d=read(p)
    add('Fresh MLP + classifier, no language alignment','MLP + classifier',d['results'],
        'Fixed final epoch 8, encoder/Qwen frozen','Matched 8-epoch experiment',p)
    for key,name,trained in [('nets','Movement-only NETS-style','Encoder + classifier'),
        ('joint','Joint language path','Encoder + MLP + classifier'),
        ('frozen-mlp','Language path with frozen V1 MLP','Encoder + classifier')]:
        p=f'activity-finetune-{key}-2026-10-25/results.json';d=read(p)
        add(name,trained,d['results'],f"Selected epoch {d['selected_epoch']}, stopped {d['last_epoch']}; max30/patience8, Validation selection",
            'Encoder fine-tuning',p)
    # Full diagnostics included separately so exploratory variants are not hidden.
    p='activity-v1-investigation-2026-10-25/saved_feature_diagnostics.json';d=read(p)
    for key,m in d['results'].items():
        add('Regularization/PCA: '+key,'Classifier only',m['selected_fit'],
            'Training-game cross-validation selects regularization/PCA; separate fitting procedure','Diagnostics',p)
    p='activity-v1-investigation-2026-10-25/readout_diagnostics.json';d=read(p)
    for key,m in d['results'].items():
        add('Readout: '+key,'Classifier only',m,'Fixed L2 final fit','Diagnostics',p)
    for key in ('saved_classifier_on_reversed_order',):
        add('Reverse names+vectors, unchanged original classifier','None',
            {part:d['order_effect_using_unchanged_original_classifier'][part][key] for part in ('Training','Validation')},
            'Inference-only order perturbation; not a new fitted classifier','Diagnostics',p)
    p='activity-v1-investigation-2026-10-25/scale_control.json';d=read(p)
    add('Rescale projected tokens to vocabulary median norm','Classifier only',d['results'],
        'Fixed scalar from Training token norms; final head fit','Diagnostics',p)
    result={'status':'complete','rows':rows,'source_sha256':sources,'new_testing_evaluation':False,
        'scope':'All rows use existing565Training/184Validation two-class scenes. Validation is repeatedly used development data. One seed; windows correlated within games.',
        'interpretation':'Compare within matched protocol groups first. Different heads, pooling/ball access, fitting, selection and budgets prevent treating the entire table as a controlled leaderboard. Historical Testing stays in original reports; no Testing copied or evaluated here.'}
    (base/'activity-experiment-overview-2026-10-25.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    result=run(Path(__file__).resolve().parents[2])
    print(f"Collected {len(result['rows'])} saved comparisons; no model inference or fitting.")
