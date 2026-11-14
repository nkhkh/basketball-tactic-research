"""Prepare/recover and run45component fits, fixed Testing and saved-only audit."""
import fcntl,json,subprocess,sys,time,statistics
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from src.data.movement_pairs import file_hash
from src.training.component_deadline import NAME,DEADLINE,check_deadline
REFERENCE='activity-three-ball-joint-label-budget-2026-11-01'
METHODS=['unaligned_qwen','aligned_bypass','unaligned_bypass']
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def prepare(root):
    root=Path(root);out=root/'outputs/classification'/NAME;old=root/'outputs/classification'/REFERENCE
    # All prior studies are complete and independently audited before this one begins.
    for name in [REFERENCE,'activity-three-ball-expanded5400-2026-11-02']:
        p=root/'outputs/classification'/name
        assert json.loads((p/'complete.json').read_text())['Testing_fits']==15
        assert json.loads((p/'completion_verification.json').read_text())['status']=='PASS'
    cfg=json.loads((root/'configs/activity_component_ablation.json').read_text())
    for key in ['encoder','alignment','random_projector']:assert file_hash(root/cfg[key+'_path'])==cfg[key+'_sha256']
    for n in ['preparation.json','subsets.json','source_hashes.json']:
        value=json.loads((old/n).read_text())
        if (out/n).exists():assert json.loads((out/n).read_text())==value
        else:write(out/n,value)
    schedule=[]
    for s in json.loads((old/'schedule.json').read_text()):
        for method in METHODS:schedule.append({**s,'fit_id':s['fit_id'].replace('three-ball',method),'method':method})
    assert len(schedule)==45
    if (out/'schedule.json').exists():assert json.loads((out/'schedule.json').read_text())==schedule
    else:write(out/'schedule.json',schedule)
    refs=json.loads((old/'reference_lock.json').read_text())
    # Lock reference metrics AND the actual selected checkpoints/evaluations, including both inspected studies.
    for run in [REFERENCE,'activity-three-ball-expanded5400-2026-11-02']:
        p=root/'outputs/classification'/run;s=root/'outputs/checkpoints/classification'/run
        files=[p/n for n in ['complete.json','completion_verification.json','runtime_source_hashes.json','per_class_comparison.csv','execution_protocol.json','testing_lock.json','subsets.json']]+list((p/'fits').glob('*/*.json'))
        files+=list((s/'fits').glob('*/best.pt'))+list((s/'fits').glob('*/evaluation.pt'))+list((s/'fits').glob('*/Testing.pt'))
        for f in files:refs['files'][str(f.relative_to(root))]=file_hash(f)
    for p,h in refs['files'].items():assert file_hash(root/p)==h,p
    if (out/'reference_lock.json').exists():assert json.loads((out/'reference_lock.json').read_text())==refs
    else:write(out/'reference_lock.json',refs)
def feasibility_gate(root,pre):
    root=Path(root);out=root/'outputs/classification'/NAME;p=out/'feasibility.json'
    if p.exists():assert json.loads(p.read_text())['passed'];check_deadline(root);return
    # Use the heavier of both completed15-fit studies as a shared workload forecast.
    histories=[]
    for name in [REFERENCE,'activity-three-ball-expanded5400-2026-11-02']:
        fits=[json.loads(f.read_text()) for f in (root/'outputs/classification'/name/'fits').glob('*/results.json')]
        histories.append({'updates':sum(x['updates'] for x in fits),'epochs':sum(x['stopped_epoch'] for x in fits)})
    updates=max(x['updates'] for x in histories);epochs=max(x['epochs'] for x in histories)
    costs={}
    for method,s in pre['methods'].items():
        fb=statistics.median(s['repeat_microbatch_FB_seconds']);chunks=(8+pre['common_microbatch']-1)//pre['common_microbatch']
        # Training+component clipping/checkpoint margin; full184Val every epoch + selectedTrain/finalTesting passes.
        costs[method]=1.5*updates*chunks*fb+1.5*(epochs*23+15*120)*s['Validation_batch8_seconds']+300
    remaining=json.loads((root/DEADLINE).read_text())['stop_work_unix']-time.time()
    estimate=sum(costs.values())+1200
    result={'passed':estimate<remaining,'methods_estimated_seconds':costs,'audit_report_reserve_seconds':1200,'projected_remaining_seconds':estimate,'available_seconds':remaining,'reference_updates':updates,'reference_epochs':epochs,'workload_margin':1.5,'estimate_not_guarantee':True,'new_fits':45,'all_checks_retained':True}
    write(p,result)
    if not result['passed']:raise RuntimeError('Full45-fit plan exceeds measured12h budget; no optimizer launch; see feasibility.json')
def run(root):
    root=Path(root);out=root/'outputs/classification'/NAME;out.mkdir(parents=True,exist_ok=True)
    guard=(out/'orchestration.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'orchestration_complete.json').exists():raise FileExistsError('Already complete')
    prepare(root)
    if not (root/DEADLINE).exists():
        now=time.time();end=now+43200
        write(root/DEADLINE,{'start_unix':now,'deadline_unix':end,'stop_work_unix':end-300,'start_UTC':datetime.fromtimestamp(now,timezone.utc).isoformat(),'deadline_UTC':datetime.fromtimestamp(end,timezone.utc).isoformat(),'deadline_Beirut':datetime.fromtimestamp(end,ZoneInfo('Asia/Beirut')).isoformat(),'max_hours':12,'resume_never_resets':True,'shutdown_reserve_seconds':300})
    def call(module,*args):
        check_deadline(root);write(out/'orchestration_live.json',{'phase':module,'status':'running'})
        subprocess.run([sys.executable,'-m',module,*args],cwd=root,check=True)
    try:
        if not (out/'complete.json').exists():call('src.training.activity_component_ablation','--train','--resume')
        call('src.evaluation.activity_component_ablation_report','--audit')
        write(out/'orchestration_complete.json',{'status':'complete','new_fits':45,'Testing_fits':45,'reused_aligned_Qwen_fits':15,'finished_unix':time.time()})
        write(out/'orchestration_live.json',{'status':'complete'})
    except BaseException as e:
        write(out/'orchestration_live.json',{'status':'stopped_incomplete','error':str(e),'recovery':'Inspect last saved checkpoint and locks; --resume never resets deadline'})
        raise
if __name__=='__main__':run(Path(__file__).resolve().parents[2])
