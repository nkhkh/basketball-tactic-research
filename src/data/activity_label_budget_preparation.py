"""Prepare paired nested Training-label budgets; never load LLM or fit models."""
from collections import Counter
import json
from pathlib import Path
import shutil
import torch

from src.data.activity import load_partition
from src.data.temporal_team import UNION
from src.data.movement_pairs import file_hash
from src.evaluation.activity_sequence import subset_indices
from src.training.activity import provenance

CONFIG='configs/activity_nets_language_label_budget.json'


def prepare(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());name=cfg['study_name']
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    if out.exists() or saved.exists():raise FileExistsError('Preserve versioned design/data')
    for key in ('encoder','alignment'):assert file_hash(root/cfg[key+'_path'])==cfg[key+'_sha256']
    interface=json.loads((root/'configs/activity_v1.json').read_text());_,_,_,manifest=provenance(root,interface)
    rows={};counts={};arrays={};quality={};hashes={}
    for part in ('Training','Validation'):
        rows[part],counts[part],arrays[part],h,quality[part]=load_partition(root,manifest,part,list(UNION));hashes.update(h)
    assert [len(rows[p]) for p in ('Training','Validation')]==[565,184]
    previous=json.loads((root/'outputs/classification/activity-v2-temporal-team-finetuning-2026-10-31/A/selection.json').read_text())['rows']
    assert rows==previous
    assert not {r['game_id'] for r in rows['Training']}&{r['game_id'] for r in rows['Validation']}
    subsets=[];schedule=[]
    for seed in cfg['seeds']:
        prior=set()
        for fraction in cfg['fractions']:
            ids=subset_indices(rows['Training'],fraction,seed).tolist()
            assert prior<=set(ids) and len(ids)==len(set(ids));prior=set(ids)
            selected=[rows['Training'][i] for i in ids]
            key=f'seed{seed}-pct{round(100*fraction):03d}'
            entry={'key':key,'seed':seed,'fraction':fraction,'indices':ids,'Training_count':len(ids),
                'actual_Training_fraction':len(ids)/565,'classes':dict(Counter(r['kind'] for r in selected)),
                'by_game':{g:dict(Counter(r['kind'] for r in selected if r['game_id']==g)) for g in sorted({r['game_id'] for r in selected})},
                'window_ids':[r['window_id'] for r in selected]}
            assert len(entry['by_game'])==6 and len(entry['classes'])==2
            subsets.append(entry)
            for method in cfg['methods']:
                schedule.append({'fit_id':method+'-'+key,'method':method,'subset_key':key,'seed':seed,'Training_count':len(ids),
                    'Validation_count':184,'max_epochs':30,'maximum_updates':30*((len(ids)+7)//8),'activity_tuned_start':False})
    assert len(schedule)==cfg['planned_fits']==30
    # Save/cache original coordinates only. There are no encoder or language forwards.
    out.mkdir(parents=True);saved.mkdir(parents=True)
    labels={p:torch.tensor([interface['classes'].index(r['kind']) for r in v]) for p,v in rows.items()}
    torch.save({'inputs':arrays,'labels':labels,'rows':rows,'observed_offsets':list(UNION)},saved/'data.pt')
    for name,value in [('protocol.json',cfg),('subsets.json',subsets),('schedule.json',schedule),
                       ('selection.json',{'rows':rows,'counts':counts,'quality':quality})]:
        (out/name).write_text(json.dumps(value,indent=2)+'\n')
    for p in [CONFIG,'src/data/activity_label_budget_preparation.py','src/data/activity.py','src/data/temporal_team.py',
              'src/evaluation/activity_sequence.py','src/models/temporal_team_language.py','src/models/activity_finetuning.py',
              'src/models/movement.py','src/training/activity.py','configs/activity_v1.json','configs/data_preparation.json',
              cfg['encoder_path'],cfg['alignment_path'],'data/processed/two_second_v1/manifest.json']:
        hashes[p]=file_hash(root/p)
        if p.startswith(('src/','configs/')):
            target=out/'sources'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,target)
    (out/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    receipt={'status':'DESIGN_AND_PAIRED_DATA_PREPARED_NOT_TRAINED','planned_fits':30,'paired_subsets':15,
        'budget_counts':{str(round(100*f)):next(s['Training_count'] for s in subsets if s['fraction']==f) for f in cfg['fractions']},
        'data_cache':str((saved/'data.pt').relative_to(root)),'data_cache_sha256':file_hash(saved/'data.pt'),
        'encoder_forwards':0,'llm_forwards':0,'optimizer_steps':0,'Testing_tracking_loaded':False,
        'scaler_fitted':False,'independent_activity_label_free_starts_required':True,'automatic_training':False}
    (out/'preparation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':prepare(Path(__file__).resolve().parents[2])
