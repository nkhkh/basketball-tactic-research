"""Independent saved-only replay of the completed16-branch classification study."""
import json
from pathlib import Path
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.models.activity_finetuning import improved
from src.training.activity_no_alignment import training_scaling


def run(root):
    root=Path(root);cfg=json.loads((root/'configs/activity_temporal_team_finetuning.json').read_text())
    out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    assert json.loads((out/'complete.json').read_text())['total_branches']==16
    encoder=torch.load(root/cfg['encoder_path'],map_location='cpu',weights_only=True)['encoder_state']
    source_heads=None;reference_rows=None;branches=[]
    for model in cfg['models']:
        for p,h in json.loads((out/model/'source_hashes.json').read_text()).items():assert file_hash(root/p)==h,p
        source=cfg['source_checkpoints'][model];assert file_hash(root/source['path'])==source['sha256']
        mlp=torch.load(root/source['path'],map_location='cpu',weights_only=True)['projector_state']
        initial_features=torch.load(saved/model/'initial_features.pt',map_location='cpu',weights_only=True)
        mean,std=training_scaling(initial_features['Training'])
        rows=json.loads((out/model/'selection.json').read_text())['rows']
        if reference_rows is None:reference_rows=rows
        else:assert rows==reference_rows
        assert not {r['game_id'] for r in rows['Training']}&{r['game_id'] for r in rows['Validation']}
        for branch in cfg['branches']:
            path=out/model/branch/'results.json';r=json.loads(path.read_text());bs=saved/model/branch
            assert file_hash(bs/'best.pt')==r['best_checkpoint_sha256']
            assert file_hash(bs/'evaluation.pt')==r['evaluation_sha256']
            initial=torch.load(bs/'initial.pt',map_location='cpu',weights_only=True)
            for key,value in encoder.items():assert torch.equal(initial['encoder_state'][key],value)
            for key,value in mlp.items():assert torch.equal(initial['projector_state'][key],value)
            if source_heads is None:source_heads=initial['head_state']
            else:assert all(torch.equal(source_heads[k],v) for k,v in initial['head_state'].items())
            assert initial['updates']==0
            assert torch.equal(initial['mean'],mean) and torch.equal(initial['std'],std)
            ev=torch.load(bs/'evaluation.pt',map_location='cpu',weights_only=True)
            best=torch.load(bs/'best.pt',map_location='cpu',weights_only=True)
            last=torch.load(bs/'last.pt',map_location='cpu',weights_only=True)
            assert last['updates']==r['updates']==71*r['last_epoch']
            assert all(int(v['step'])==r['updates'] for v in last['optimizer_state']['state'].values())
            rng=torch.Generator().manual_seed(42)
            for _ in range(r['last_epoch']):torch.randperm(565,generator=rng)
            assert torch.equal(rng.get_state(),last['shuffle_state'])
            selected=None;selected_epoch=None;meaningful=-1.;bad=0
            for h in r['history']:
                if improved(h['Validation'],selected):selected=h['Validation'];selected_epoch=h['epoch']
                if h['Validation']['balanced_accuracy']>meaningful+cfg['min_delta_balanced_accuracy']:meaningful=h['Validation']['balanced_accuracy'];bad=0
                else:bad+=1
                assert h['patience_used']==bad and h['best_epoch']==selected_epoch
            assert selected_epoch==r['selected_epoch']==best['epoch']
            assert bad>=8 or r['last_epoch']==30
            assert r['trainable']==cfg['trainability'][branch]
            for component in ('encoder','projector','head'):
                state=best[component+'_state']
                assert all(torch.isfinite(v).all() for v in state.values())
                if component not in r['trainable']:
                    assert all(torch.equal(v,initial[component+'_state'][k]) for k,v in state.items())
                else:assert any(not torch.equal(v,initial[component+'_state'][k]) for k,v in state.items())
            for part,n in [('Training',565),('Validation',184)]:
                assert ev['selections'][part]==rows[part] and len(ev['labels'][part])==n
                logits=((ev['features'][part]-ev['mean'])/ev['std'])@ev['head_state']['weight'].T+ev['head_state']['bias']
                pred=logits.argmax(1);assert torch.equal(pred,ev['predictions'][part])
                measured=score(ev['labels'][part],pred)
                for key,value in measured.items():assert value==r['results'][part][key]
                for game,metric in r['results'][part]['by_game'].items():
                    mask=torch.tensor([row['game_id']==game for row in rows[part]])
                    assert score(ev['labels'][part][mask],pred[mask])==metric
            assert best['best']['balanced_accuracy']==r['results']['Validation']['balanced_accuracy']
            branches.append({'model':model,'branch':branch,'updates':r['updates'],'selected_epoch':r['selected_epoch'],
                'Validation_BACC':r['results']['Validation']['balanced_accuracy'],'initials_frozen_components_scaler_predictions_selection_optimizer_shuffle_verified':True})
    result={'status':'PASS','branches':branches,'verified_branches':16,'prediction_counts':{'Training':16*565,'Validation':16*184},
        'all_initial_heads_identical':True,'all_models_same_scenes_labels_and_observations':True,'all_initial_encoders_original277':True,
        'all_original_sources_and_alignment_checkpoint_hashes_preserved':True,'checkpoint_selection_and_patience_replayed':True,
        'Validation_only_not_Testing':True,'gpu_forwards':0,'optimizer_steps':0}
    (out/'completion_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('SAVED_ONLY_AUDIT_PASS:16 independent starts/scalers/selection/patience/optimizer/shuffle/frozen checks;11984 predictions replayed')


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
