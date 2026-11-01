"""Separate pinned V2 candidate setup/loader. Never edits the V1 configuration."""
import argparse
import json
import os
from pathlib import Path
import time

from src.data.movement_pairs import file_hash

CONFIG = 'configs/language_model_v2_qwen3_1_7b.json'
MODEL = 'Qwen/Qwen3-1.7B'


def load_frozen_v2_language(root, device='mps', config_name=CONFIG):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    root=Path(root)
    config=json.loads((root/config_name).read_text())
    snapshot=root/config['local_snapshot']
    if snapshot.name!=config['revision'] or not snapshot.is_dir():
        raise ValueError('Pinned candidate snapshot unavailable')
    if device not in ('cpu','mps'):
        raise ValueError('Expected cpu or mps')
    if device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Host Apple GPU access required')
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,
        dtype=getattr(torch,config['dtype']),attn_implementation=config['attention_implementation'])
    model.requires_grad_(False).eval().to(device)
    return tokenizer,model,config


def setup(root, download=False):
    if not download:raise ValueError('Explicit --download required')
    root=Path(root);started=time.perf_counter()
    os.environ['HF_HOME']=str(root/'outputs/checkpoints/llm/home')
    os.environ['HF_XET_CACHE']=str(root/'outputs/checkpoints/llm/xet')
    os.environ['HF_HUB_DISABLE_XET']='1'
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    # Hub evaluates transport flags at import time, before Transformers imports it.
    import torch
    import transformers
    from huggingface_hub import HfApi, snapshot_download
    out=root/'outputs/llm_setup/qwen3-1.7b-2026-10-28'
    if (out/'setup.json').exists():
        raise FileExistsError('Model already set up; use the local-only loader')
    plan=json.loads((root/'configs/alignment_v2_training_plan.json').read_text())
    originals=[root/'configs/language_model.json',root/plan['movement_encoder']['path'],
        root/'outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/connector.pt']
    original_hashes={str(p.relative_to(root)):file_hash(p) for p in originals}
    path=root/CONFIG
    prior=json.loads(path.read_text()) if path.exists() else None
    if prior and prior['model_id']!=MODEL:raise ValueError('Refuse unrelated configuration')
    print('Resolving public model revision:',MODEL,flush=True)
    info=HfApi().model_info(MODEL,revision=prior['revision'] if prior else 'main',files_metadata=True,token=False)
    revision=info.sha
    if prior:assert revision==prior['revision']
    config={'model_id':MODEL,'revision':revision,'local_snapshot':None,'dtype':'float32',
        'attention_implementation':'eager','thinking_enabled':False,'frozen':True,
        'projector':{'input_dim':96,'hidden_dim':512},
        'status':'candidate setup in progress; not selected for alignment',
        'note':'Separate V2 candidate. Setup only: no reader screening, generated answers, projector initialization, gradients or training. Interface/precision to review before later screening.'}
    path.write_text(json.dumps(config,indent=2)+'\n')
    weight_metadata={s.rfilename:{'size':s.size,'sha256':s.lfs.sha256 if s.lfs else None}
        for s in info.siblings if s.rfilename.endswith('.safetensors')}
    print('Pinned revision:',revision,'weight bytes:',sum(v['size'] or 0 for v in weight_metadata.values()),flush=True)
    snapshot=Path(snapshot_download(MODEL,revision=revision,cache_dir=root/'outputs/checkpoints/llm/hub',token=False,max_workers=2,
        allow_patterns=['config.json','generation_config.json','tokenizer.json','tokenizer_config.json',
            'vocab.json','merges.txt','*.safetensors','*.safetensors.index.json','README.md','LICENSE']))
    assert snapshot.name==revision
    file_receipts={}
    print('Download complete; verifying local artifacts',flush=True)
    for p in sorted(snapshot.iterdir()):
        if not p.is_file():continue
        digest=file_hash(p)
        if p.name in weight_metadata:
            expected=weight_metadata[p.name]
            assert p.stat().st_size==expected['size']
            if expected['sha256']:assert digest==expected['sha256']
        file_receipts[p.name]={'bytes':p.stat().st_size,'sha256':digest}
    assert set(weight_metadata)<=set(file_receipts)
    config['local_snapshot']=str(snapshot.relative_to(root))
    config['status']='downloaded; load verification in progress'
    path.write_text(json.dumps(config,indent=2)+'\n')
    print('Loading frozen candidate on host MPS; no forward pass or generation',flush=True)
    tokenizer,model,_=load_frozen_v2_language(root,'mps')
    assert model.config.model_type=='qwen3' and model.config.hidden_size==2048
    assert model.get_input_embeddings().weight.shape[1]==2048
    assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
    templates={}
    for thinking in (False,True):
        ids=tokenizer.apply_chat_template([{'role':'user','content':'Setup template check.'}],
            tokenize=True,add_generation_prompt=True,enable_thinking=thinking)
        assert ids and max(ids)<model.get_input_embeddings().num_embeddings
        templates[str(thinking)]={'input_tokens':len(ids)}
    for p,h in original_hashes.items():assert file_hash(root/p)==h
    config.update(status='installed and frozen-load verified; candidate only, reader not yet selected',hidden_size=model.config.hidden_size)
    path.write_text(json.dumps(config,indent=2)+'\n')
    result={'status':'setup complete','model_id':MODEL,'revision':revision,'config_path':CONFIG,
        'local_snapshot':config['local_snapshot'],'hidden_size':model.config.hidden_size,
        'parameter_count':sum(p.numel() for p in model.parameters()),'dtype':str(next(model.parameters()).dtype),
        'device':str(model.device),'all_parameters_frozen':True,'model_in_eval_mode':not model.training,
        'chat_template_tokenization_checks':templates,'files':file_receipts,'original_hashes_unchanged':original_hashes,
        'torch':str(torch.__version__),'transformers':transformers.__version__,
        'generated_answers':0,'forward_passes':0,'optimizer_steps':0,'mlp_initialized':False,
        'reader_screening_started':False,'testing_accessed':False,'alignment_backbone_selected':False,
        'elapsed_seconds':time.perf_counter()-started,'setup_source_sha256':file_hash(Path(__file__))}
    out.mkdir(parents=True,exist_ok=True)
    target=out/'setup.json'
    if target.exists():raise FileExistsError('Preserve existing setup receipt')
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','model_id','revision','hidden_size','parameter_count','device','elapsed_seconds')},indent=2),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',action='store_true');args=parser.parse_args()
    setup(Path(__file__).resolve().parents[2],args.download)
