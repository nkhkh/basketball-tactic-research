"""Accepted5400QA orchestration; immutable references and common deadline."""
import argparse,fcntl,json,subprocess,sys,time,statistics
from pathlib import Path
from datetime import datetime,timezone
from src.data.movement_pairs import file_hash
from src.training.expanded_deadline import check_deadline,DEADLINE
BASE='outputs/experiments/expanded5400-2026-11-02'
ALIGN='alignment-v2-temporal-team-expanded5400-2026-11-02'
CLASS='activity-three-ball-expanded5400-2026-11-02'
REF='activity-three-ball-joint-label-budget-2026-11-01'
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def feasibility_gate(root,pre):
    root=Path(root);p=root/BASE/'feasibility.json'
    if p.exists():
        assert json.loads(p.read_text())['passed'];check_deadline(root);return
    # Actual completed classifier update counts and representative measured FB; reserve eval/checkpoint time.
    ref=root/'outputs/classification'/REF
    updates=sum(json.loads(f.read_text())['updates'] for f in (ref/'fits').glob('*/results.json'))
    cp=json.loads((ref/'preflight.json').read_text())['methods']['three_ball']
    classifier_seconds=updates*2*cp['sample_microbatch_forward_backward_seconds']*1.35+1800
    alignment_seconds=pre['seconds_per_new_forward_backward_median']*21600*1.2
    evaluation_seconds=pre['measured_validation_seconds_per_QA']*7500*1.3+pre['measured_generation_seconds_per_QA']*750*1.3
    remaining=json.loads((root/DEADLINE).read_text())['stop_work_unix']-time.time()
    estimate=alignment_seconds+classifier_seconds+evaluation_seconds+900
    result={'passed':estimate<remaining,'alignment_seconds':alignment_seconds,'classification_seconds':classifier_seconds,'QA_evaluation_seconds':evaluation_seconds,'audit_reserve_seconds':900,'projected_remaining_seconds':estimate,'available_seconds':remaining,'reference_total_updates':updates,'estimate_not_guarantee':True,'unchanged_checks_and15fits':True}
    write(p,result)
    if not result['passed']:raise RuntimeError('Measured full-methodology estimate exceeds remaining12h budget; no optimizer launched. See feasibility.json')
def prepare_classification(root):
    root=Path(root);old=root/'outputs/classification'/REF;out=root/'outputs/classification'/CLASS
    out.mkdir(parents=True,exist_ok=True)
    source=root/'outputs/checkpoints/alignment'/ALIGN/'B/epoch4.pt'
    assert json.loads((root/'outputs/alignment'/ALIGN/'complete.json').read_text())['status']=='complete'
    cfg=json.loads((root/'configs/activity_three_ball_joint_label_budget.json').read_text())
    cfg.update(study_name=CLASS,alignment_path=str(source.relative_to(root)),alignment_sha256=file_hash(source),reference_policy='Reuse immutable NETS/single and smallQA threeBall references;5400QA alignment epoch4 only',pretraining_budget='5400QA fourepochs; trajectory/Qwen unchanged')
    config=root/'configs/activity_expanded5400_joint.json'
    if config.exists():assert json.loads(config.read_text())==cfg
    else:write(config,cfg)
    for n in ['preparation.json','subsets.json','schedule.json']:
        value=json.loads((old/n).read_text())
        if (out/n).exists():assert json.loads((out/n).read_text())==value
        else:write(out/n,value)
    refs=json.loads((old/'reference_lock.json').read_text())
    for f in [old/'complete.json',old/'completion_verification.json',old/'runtime_source_hashes.json',old/'per_class_comparison.csv']+list((old/'fits').glob('*/*.json'))+list((root/'outputs/checkpoints/classification'/REF/'fits').glob('*/best.pt')):
        refs['files'][str(f.relative_to(root))]=file_hash(f)
    for p,h in refs['files'].items():assert file_hash(root/p)==h
    if (out/'reference_lock.json').exists():assert json.loads((out/'reference_lock.json').read_text())==refs
    else:write(out/'reference_lock.json',refs)
    if not (out/'source_hashes.json').exists():write(out/'source_hashes.json',json.loads((old/'source_hashes.json').read_text()))
def run(root):
    root=Path(root);base=root/BASE;base.mkdir(parents=True,exist_ok=True)
    guard=(base/'process.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (root/DEADLINE).exists():
        now=time.time();write(root/DEADLINE,{'start_unix':now,'deadline_unix':now+43200,'stop_work_unix':now+42900,'start_UTC':datetime.fromtimestamp(now,timezone.utc).isoformat(),'deadline_UTC':datetime.fromtimestamp(now+43200,timezone.utc).isoformat(),'timezone':'Asia/Beirut','reserve_shutdown_seconds':300,'resume_never_resets':True})
    def call(module,*args):
        check_deadline(root);write(base/'live.json',{'phase':module,'status':'running'})
        subprocess.run([sys.executable,'-m',module,*args],cwd=root,check=True)
    if not (root/'outputs/alignment'/ALIGN/'complete.json').exists():call('src.training.alignment_expanded5400','--train','--resume')
    call('src.evaluation.alignment_expanded5400_audit')
    prepare_classification(root)
    if not (root/'outputs/classification'/CLASS/'complete.json').exists():call('src.training.activity_expanded5400_joint','--train','--resume')
    call('src.evaluation.activity_expanded5400_report','--audit')
    write(base/'complete.json',{'status':'complete','alignment':ALIGN,'classification':CLASS,'finished_unix':time.time()})
if __name__=='__main__':run(Path(__file__).resolve().parents[2])
