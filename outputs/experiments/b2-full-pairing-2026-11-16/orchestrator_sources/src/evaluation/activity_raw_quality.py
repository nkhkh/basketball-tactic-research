"""Bounded raw-frame verification for the184 selected Validation histories only."""
import gzip
import json
import math
from pathlib import Path
import torch
from src.data.movement_pairs import file_hash


def run(root):
    name='activity-diagnosis-sequence-2026-10-25';out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    target=out/'raw_tracking_quality.json'
    if target.exists():raise FileExistsError('Keep raw quality audit')
    d=torch.load(saved/'features.pt',weights_only=True,map_location='cpu');p=torch.load(saved/'probes.pt',weights_only=True,map_location='cpu')
    offsets=json.loads((root/'configs/activity_v1.json').read_text())['input_offsets'];rows=d['selections']['Validation'];frames={};hashes={}
    for game in sorted({r['game_id'] for r in rows}):
        needed={r['start_frame']+o for r in rows if r['game_id']==game for o in offsets}
        path=root/'data/raw/skillcorner/data/matches'/game/f'{game}_tracking_data.jsonl.gz';hashes[str(path.relative_to(root))]=file_hash(path)
        with gzip.open(path,'rt') as stream:
            for line in stream:
                r=json.loads(line);frame=r['frameIdx']
                if frame in needed:frames[(game,frame)]=r
                if frame>max(needed):break
        assert needed<={f for g,f in frames if g==game}
    values=[]
    for i,row in enumerate(rows):
        ball=[];flags=[];errors=[]
        for offset in offsets:
            obj=frames[(row['game_id'],row['start_frame']+offset)]['ball'];rotation=row['xy_rotation_multiplier']
            ball.append([rotation*obj['xyz'][0],rotation*obj['xyz'][1]]);flags.append(bool(obj['isDetected']))
            if obj.get('predError') is not None and math.isfinite(obj['predError']):errors.append(obj['predError'])
        torch.testing.assert_close(torch.tensor(ball),d['inputs']['Validation'][i,:,10],atol=0,rtol=0)
        assert not any(flags)
        values.append({'window_id':row['window_id'],'raw_ball_detected_samples':sum(flags),'source_samples':len(flags),
            'provider_ball_predError_mean_feet':sum(errors)/len(errors) if errors else None})
    y=d['labels']['Validation'];geo=p['predictions']['geometry_with_ball']['Validation'];q=p['predictions']['Qwen_last']['Validation']
    groups={'geometry_right_Qwen_wrong':(geo==y)&(q!=y),'Qwen_right_geometry_wrong':(geo!=y)&(q==y),'both_wrong':(geo!=y)&(q!=y),'both_right':(geo==y)&(q==y)}
    summary={name:{'scenes':int(mask.sum()),'provider_ball_predError_mean_feet':sum(values[i]['provider_ball_predError_mean_feet'] for i in mask.nonzero().flatten().tolist())/int(mask.sum())} for name,mask in groups.items()}
    report={'selected_Validation_scenes':184,'samples_counting_each_history':1840,'all1840raw_ball_detection_flags_zero':True,
        'all_selected_raw_ball_xy_exactly_match_prepared':True,'groups':summary,'per_window':values,'raw_file_hashes':hashes,
        'dictionary_path':'data/raw/skillcorner/docs/data_dictionary/tracking_data.md','dictionary_sha256':file_hash(root/'data/raw/skillcorner/docs/data_dictionary/tracking_data.md'),
        'source_sha256':file_hash(Path(__file__)),
        'limits':'Read only selected Validation game raw frames. isDetected0 is documented as extrapolated; flag has no variation so cannot explain disagreement groups. predError is provider expected uncertainty, not measured error or independent ground truth. Does not invalidate ball features or establish label errors. No raw/prepared changes, new global audit, Training or Testing.'}
    target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
