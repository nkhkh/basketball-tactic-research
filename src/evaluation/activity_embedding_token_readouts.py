"""Frozen Qwen readout review, Training/Validation geometry probes only."""
from pathlib import Path
from datetime import datetime,timezone
import json,time,shutil
import torch
from src.evaluation.activity_embedding_retention import write,metrics,NAME
from src.evaluation.activity_embedding_retention_cv import game_cv_predict,ALPHAS
from src.evaluation.activity_readouts import named_prefix
from src.models.language_v2 import load_frozen_v2_language
from src.data.movement_pairs import file_hash


def run(root):
    torch.set_num_threads(2);root=Path(root);tick=time.time()
    dest=root/'outputs/classification'/NAME/'diagnostics/embedding_token_readouts'
    saved=root/'outputs/checkpoints/classification'/NAME/'embedding_token_readouts'
    cv=root/'outputs/checkpoints/classification'/NAME/'embedding_retention_train_cv'
    if (dest/'complete.json').exists():raise FileExistsError('Completed review preserved')
    dest.mkdir(parents=True,exist_ok=True);saved.mkdir(parents=True,exist_ok=True)
    data=torch.load(cv/'targets.pt',map_location='cpu',weights_only=True)
    targets,groups,binary_names,rows,folds=[data[k] for k in ['targets','groups','binary_names','rows','folds']]
    assert set(targets)=={'Training','Validation'}
    protocol_path=root/'outputs/classification'/NAME/'execution_protocol.json';interface=json.loads(protocol_path.read_text())['interface']
    models=['original_alignment','ours_seed42','ours_seed7','ours_seed123']
    names=[f'{w} {g}' for w in ('Earlier','Middle','Later') for g in ('Offense','Defense','Ball')]
    readouts=['last_input_replay','nine_vector_hidden_concat','three_ball_hidden_concat','last_ball_hidden','mean_nine_vector_hidden','layer14_last_input','layer21_last_input']
    write(dest/'protocol.json',{'created_UTC':datetime.now(timezone.utc).isoformat(),'scope':'All4language models: alignment-only plus selected3full-data seeds; same565Training/184Validationgeometry targets; noTesting',
        'motivation':'Prior frozen-stage review found lower precise-distance recovery after single last-input Qwen readout. Targeted posthoc readout followup, not blind Validation/model selection.',
        'readouts_predeclared':readouts,'layers':'Qwen hidden_states[14]/[21], plus final normalized last_hidden_state at actual vector positions. Final vector order Earlier/Middle/Later x Offense/Defense/Ball.',
        'fit':'Same six held-Training-game CV folds, same kernel/scaling/alpha grid, per-target-family selection. No Validation strength selection or activity-head fitting.',
        'alphas':ALPHAS,'inference':'Frozen pinnedQwen1.7B nonthinkingfloat32/eager, batch4, local files only, no generation or gradients','replay_tolerance':{'atol':.002,'rtol':.002},
        'limits':'Position concatenation raises width2048to18432; capacity/position/count change together. Autoregressive vector outputs see different prefix lengths. Recoverability is not activity classification gain or causal proof of loss.',
        'original_model_optimizer_steps':0,'Testing_opened':False})
    sources=['src/evaluation/activity_embedding_token_readouts.py','src/evaluation/activity_embedding_retention_cv.py','src/evaluation/activity_embedding_retention.py','src/evaluation/activity_readouts.py','src/models/language_v2.py','configs/language_model_v2_qwen3_1_7b.json',str(protocol_path.relative_to(root)),str((cv/'targets.pt').relative_to(root))]
    hashes={p:file_hash(root/p) for p in sources}
    for p in sources[:6]:
        if p.startswith(('src/','configs/')):
            path=dest/'sources'/p;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,path)
    tokenizer,llm,cfg=load_frozen_v2_language(root,'mps')
    assert cfg['revision']=='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
    versions=[p._version for p in llm.parameters()];results=[];replay=[];forward_batches=0
    for model in models:
        projected_path=cv/f'{model}__projected_9tokens.pt';old_path=cv/f'{model}__Qwen_last_input.pt'
        hashes[str(projected_path.relative_to(root))]=file_hash(projected_path);hashes[str(old_path.relative_to(root))]=file_hash(old_path)
        projected=torch.load(projected_path,map_location='cpu',weights_only=True)['features']
        old=torch.load(old_path,map_location='cpu',weights_only=True)['features']
        features={r:{} for r in readouts};model_delta=0.
        with torch.inference_mode():
            for part,x in projected.items():
                chunks={r:[] for r in readouts};positions_saved=None
                for start in range(0,len(x),4):
                    block=x[start:start+4].reshape(-1,9,2048).to('mps')
                    prefix,positions=named_prefix(tokenizer,llm,block,names,interface)
                    v=llm.model(**prefix,use_cache=False,return_dict=True,output_hidden_states=True)
                    hidden=v.last_hidden_state
                    current={'last_input_replay':hidden[:,-1],
                        'nine_vector_hidden_concat':hidden[:,positions].flatten(1),
                        'three_ball_hidden_concat':hidden[:,[positions[i] for i in [2,5,8]]].flatten(1),
                        'last_ball_hidden':hidden[:,positions[8]],
                        'mean_nine_vector_hidden':hidden[:,positions].mean(1),
                        'layer14_last_input':v.hidden_states[14][:,-1],
                        'layer21_last_input':v.hidden_states[21][:,-1]}
                    actual=current['last_input_replay'].cpu();expected=old[part][start:start+len(block)]
                    torch.testing.assert_close(actual,expected,atol=.002,rtol=.002)
                    model_delta=max(model_delta,float((actual-expected).abs().max()))
                    for key,value in current.items():chunks[key].append(value.cpu())
                    positions_saved=positions;forward_batches+=1
                    del v,hidden,current,prefix,block
                    if start%128==0:
                        live={'phase':'extracting_frozen_Qwen_readouts','model':model,'partition':part,'completed':min(start+4,len(x)),'total':len(x),'elapsed_seconds':time.time()-tick}
                        write(dest/'live.json',live);print(json.dumps(live),flush=True)
                for readout in readouts:features[readout][part]=torch.cat(chunks[readout])
                replay.append({'model':model,'partition':part,'vector_positions':positions_saved,'max_absolute_last_input_replay_delta':model_delta})
        assert versions==[p._version for p in llm.parameters()] and not llm.training and all(not p.requires_grad and p.grad is None for p in llm.parameters())
        torch.save(features,saved/f'{model}__features.pt')
        for readout,f in features.items():
            pred,desc,solutions=game_cv_predict(f['Training'],f['Validation'],targets['Training'],folds,groups)
            r={'model':model,'stage':readout,**desc,'readouts':{}}
            for kernel,value in pred.items():
                r['readouts'][kernel]={'selected_alpha':value['selected_alpha'],'Validation':metrics(targets['Validation'],value['Validation_prediction'],targets['Training'],groups,binary_names),'permuted_Validation':metrics(targets['Validation'],value['permuted_Validation_prediction'],targets['Training'],groups,binary_names),'Training_oof':metrics(targets['Training'],value['Training_oof_prediction'],targets['Training'],groups,binary_names),'Training_CV_standardized_MSE':value['Training_CV_standardized_MSE']}
            torch.save({'predictions':pred,'solutions':solutions},saved/f'{model}__{readout}__probe.pt');results.append(r);write(dest/'results.partial.json',results)
            m=r['readouts']['linear']['Validation'];print('TOKEN_RETENTION',model,readout,'localR2',round(m['nearest_two_ball_distances_ft']['R2_mean'],3),'switchAUC',round(m[binary_names[0]]['ROC_AUC'],3),flush=True)
        del features,projected,old
    for p,h in hashes.items():assert file_hash(root/p)==h,p
    for r in results:
        saved_pred=torch.load(saved/f"{r['model']}__{r['stage']}__probe.pt",weights_only=True)
        for kernel,v in saved_pred['predictions'].items():assert metrics(targets['Validation'],v['Validation_prediction'],targets['Training'],groups,binary_names)==r['readouts'][kernel]['Validation']
    write(dest/'results.json',results);write(dest/'source_hashes.json',hashes)
    write(dest/'verification.json',{'status':'PASS','model_parameter_versions_unchanged':True,'all_gradients_absent':True,'all_last_input_features_replayed_within_declared_tolerance':replay,'source_hashes_unchanged':True,'saved_probe_metric_replay':True,'Testing_opened':False,'Qwen_forward_batches':forward_batches,'generated_answers':0,'original_model_optimizer_steps':0})
    write(dest/'complete.json',{'status':'complete','models':len(models),'readouts':len(results),'elapsed_seconds':time.time()-tick,'verification':'PASS'})
    write(dest/'live.json',{'phase':'complete','readouts':len(results)})
    print('TOKEN_RETENTION_COMPLETE',round(time.time()-tick,1),'seconds',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
