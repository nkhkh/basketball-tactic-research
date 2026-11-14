"""Saved-only matched NETS/smallQA/expandedQA classification audit and report."""
import argparse,json,csv,statistics
from pathlib import Path
from src.evaluation import activity_three_ball_joint_report as previous
NAME='activity-three-ball-expanded5400-2026-11-02'
SMALL='activity-three-ball-joint-label-budget-2026-11-01'
def report(root,audit=False):
    previous.NAME=NAME
    if audit:previous.audit(root)
    records=previous.collect(root)
    old=root/'outputs/classification'/SMALL
    for spec in json.loads((old/'schedule.json').read_text()):
        f=old/'fits'/spec['fit_id'];r=json.loads((f/'results.json').read_text());t=json.loads((f/'Testing.json').read_text())
        records.append({'fit_spec':{**spec,'method':'smallQA'},'run':SMALL,'selected_epoch':r['selected_epoch'],'stopped_epoch':r['stopped_epoch'],'metrics':{**r['metrics'],'Testing':t['Testing']}})
    rows=[]
    for r in records:
        for part,m in r['metrics'].items():
            v={'run':r['run'],'method':r['fit_spec']['method'],'seed':r['fit_spec']['seed'],'Training_count':r['fit_spec']['Training_count'],'partition':part,'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'macro_f1':m['macro_f1'],'confusion_matrix':json.dumps(m['confusion_matrix'])}
            for i,c in enumerate(['pick','handoff']):
                for k in ['precision','recall','f1']:v[c+'_'+k]=m[k][i]
            rows.append(v)
    out=root/'outputs/classification'/NAME
    with (out/'per_class_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text='# Expanded5400QA alignment: matched joint classification\n\nFourepochs/5400QA versus fourepochs/3000QA; questions, histories, exposures and compute increase together. Same encoder, Qwen, wording, classifier shape, label subsets and fitting rules. Validation184 labels used at every budget; Testing178 scenes/twogames is development-informed. No isolated causal claim or published NETS superiority.\n'
    paired=[]
    for part in ['Validation','Testing']:
        text+=f'\n## {part}: balanced accuracy mean ± sample SD\n\n| Labels | NETS-style | SmallQA threeBall | ExpandedQA threeBall |\n|---:|---:|---:|---:|\n'
        for n in [28,58,140,281,565]:
            cells=[]
            for m in ['nets','smallQA','three_ball']:
                a=[x['balanced_accuracy']*100 for x in rows if x['Training_count']==n and x['partition']==part and x['method']==m];assert len(a)==3
                cells.append(f'{statistics.mean(a):.2f} ± {statistics.stdev(a):.2f}')
            text+=f'|{n}|'+ '|'.join(cells)+'|\n'
            for ref in ['nets','smallQA']:
                d=[next(x['balanced_accuracy'] for x in rows if x['Training_count']==n and x['partition']==part and x['method']=='three_ball' and x['seed']==s)-next(x['balanced_accuracy'] for x in rows if x['Training_count']==n and x['partition']==part and x['method']==ref and x['seed']==s) for s in [42,7,123]]
                paired.append({'partition':part,'Training_count':n,'reference':ref,'paired_differences':d,'mean':statistics.mean(d),'sample_SD':statistics.stdev(d)})
    (root/'EXPANDED5400_CLASSIFICATION_RESULTS.md').write_text(text)
    (out/'paired_differences.json').write_text(json.dumps(paired,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,part in zip(axs,['Validation','Testing']):
        for m,label in [('nets','NETS-style'),('smallQA','3000QA'),('three_ball','5400QA')]:
            ns=[28,58,140,281,565];a=[[x['balanced_accuracy']*100 for x in rows if x['method']==m and x['partition']==part and x['Training_count']==n] for n in ns]
            ax.errorbar(ns,[statistics.mean(v) for v in a],yerr=[statistics.stdev(v) for v in a],marker='o',capsize=3,label=label)
        ax.set_title(part);ax.set_xlabel('Labeled Training scenes');ax.set_ylabel('Balanced accuracy (%)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=160);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');a=p.parse_args();report(Path(__file__).resolve().parents[2],a.audit)
