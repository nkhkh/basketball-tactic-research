"""Read tracking-quality flags for the fixed Validation disagreement groups."""
import gzip
import json
from pathlib import Path
import torch
from src.data.movement_pairs import file_hash


def run(root):
    name='activity-diagnosis-sequence-2026-10-25';out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    path=out/'disagreement_tracking_quality.json'
    if path.exists():raise FileExistsError('Keep prior quality report')
    data=torch.load(saved/'features.pt',weights_only=True,map_location='cpu');probes=torch.load(saved/'probes.pt',weights_only=True,map_location='cpu')
    offsets=json.loads((root/'configs/activity_v1.json').read_text())['input_offsets']
    rows=data['selections']['Validation'];wanted={r['window_id'] for r in rows};records={}
    for game in sorted({r['game_id'] for r in rows}):
        source=root/'data/processed/two_second_v1'/f'{game}.jsonl.gz'
        assert file_hash(source)==data['prepared_hashes'][str(source.relative_to(root))]
        with gzip.open(source,'rt') as stream:
            for line in stream:
                record=json.loads(line)
                if record['window_id'] in wanted:records[record['window_id']]=record
    assert set(records)==wanted
    y=data['labels']['Validation'];g=probes['predictions']['geometry_with_ball']['Validation'];q=probes['predictions']['Qwen_last']['Validation']
    groups={'geometry_right_Qwen_wrong':(g==y)&(q!=y),'Qwen_right_geometry_wrong':(g!=y)&(q==y),'both_wrong':(g!=y)&(q!=y),'both_right':(g==y)&(q==y)}
    values=[]
    for i,row in enumerate(rows):
        record=records[row['window_id']];xy=torch.tensor(record['xy'])[offsets];flags=torch.tensor(record['detected'],dtype=torch.bool)[offsets]
        torch.testing.assert_close(xy,data['inputs']['Validation'][i],atol=0,rtol=0)
        values.append({'window_id':row['window_id'],'player_detected_fraction':float(flags[:,:10].float().mean()),'ball_detected_fraction':float(flags[:,10].float().mean())})
    summary={name:{'count':int(mask.sum()),'player_detected_fraction_mean':sum(values[i]['player_detected_fraction'] for i in mask.nonzero().flatten().tolist())/max(int(mask.sum()),1),
        'ball_detected_fraction_mean':sum(values[i]['ball_detected_fraction'] for i in mask.nonzero().flatten().tolist())/max(int(mask.sum()),1),
        'windows_with_any_ball_extrapolation':sum(values[i]['ball_detected_fraction']<1 for i in mask.nonzero().flatten().tolist())} for name,mask in groups.items()}
    result={'groups':summary,'per_window':values,'probes_sha256':file_hash(saved/'probes.pt'),'source_sha256':file_hash(Path(__file__)),
        'limits':'Provider detected flags across the10 selected observations only; false means not detected/extrapolated according to existing preparation. Descriptive association, not independent accuracy/annotation verification. All coordinates remain complete. No Training/model updates/Testing or new preprocessing.'}
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
