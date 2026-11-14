"""One post-hoc input-scale control; factor fitted without labels, Training only."""
import argparse
import json
from pathlib import Path
import time
import torch
from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.models.activity import project_players,qwen_representation
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import provenance,fit_classifier,predict
from src.evaluation.embedding_probe import score


def run(root):
    started=time.perf_counter();torch.set_num_threads(8)
    cfg=json.loads((root/'configs/activity_v1.json').read_text())
    out=root/'outputs/classification/activity-v1-investigation-2026-10-25';path=out/'scale_control.json'
    if path.exists():raise FileExistsError(path)
    manifest,paths,hashes,prepared=provenance(root,cfg)
    encoder=load_frozen_encoder(paths['encoder']);context={};labels={}
    for p in ('Training','Validation'):
        rows,_,x,_,_=load_partition(root,prepared,p,cfg['input_offsets'])
        with torch.no_grad():context[p]=torch.cat([encoder(b)['context'] for b in x.split(64)])
        labels[p]=torch.tensor([cfg['classes'].index(r['kind']) for r in rows])
    del encoder
    tokenizer,llm,lcfg=load_frozen_language(root,'mps');versions=[p._version for p in llm.parameters()]
    projector=IdentifiedObjectProjector(llm.config.hidden_size,**lcfg['projector']).eval().requires_grad_(False).to('mps')
    projector.load_state_dict(torch.load(paths['connector'],map_location='cpu',weights_only=True)['projector_state'])
    features={}
    with torch.inference_mode():
        projected={p:project_players(projector,c.to('mps')) for p,c in context.items()}
        train_median=projected['Training'].norm(dim=-1).flatten().cpu().median().item()
        reference_ids=torch.linspace(0,llm.config.vocab_size-1,2000).long().to('mps')
        word_median=llm.get_input_embeddings()(reference_ids).norm(dim=-1).cpu().median().item()
        factor=word_median/train_median
        (out/'scale_protocol.json').write_text(json.dumps({'status':'One post-hoc control, fixed before Validation scoring',
            'factor':factor,'rule':'Uniform2000 vocabulary token median norm divided by Training-only projected player median norm; no labels used',
            'classifier':'Same original fixed L2=.01, Training-only fit; no grid or Testing'},indent=2)+'\n')
        for p,tokens in projected.items():
            features[p]=torch.cat([qwen_representation(tokenizer,llm,b*factor,cfg['instruction'],cfg['system'])[0].cpu() for b in tokens.split(8)])
    state,history=fit_classifier(features['Training'],labels['Training'],cfg['classifier'])
    results={p:score(labels[p],predict(state,x).argmax(1)) for p,x in features.items()}
    assert versions==[p._version for p in llm.parameters()]
    assert all(file_hash(p)==hashes[k] for k,p in paths.items())
    report={'status':'post_hoc_single_factor_control_complete','factor':factor,'Training_projected_median_norm':train_median,
        'reference_vocabulary_median_norm':word_median,'results':results,'testing_accessed':False,'model_weight_updates':0,
        'classifier_final_max_abs_gradient':history[-1]['max_abs_gradient'],'duration_seconds':time.perf_counter()-started,
        'source_sha256':file_hash(Path(__file__)),
        'limits':'One calibration factor chosen from Training/model statistics after observing large norms; no independent confirmation. Continuous tokens need not match word norms, so scale disparity alone is not a bug or causal diagnosis.'}
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if not parser.parse_args().run:raise SystemExit('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
