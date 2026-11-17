"""Render predetermined saved-error cases from existing processed coordinates."""
import json
from pathlib import Path
import statistics
import torch
from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.data.temporal_team import UNION
from src.training.activity import provenance


def run(root):
    root=Path(root);base=root/'outputs/classification/activity-nets-language-label-budget-2026-11-01';dest=base/'diagnostics'
    cases=json.loads((dest/'scene_review_shortlist.json').read_text())
    cfg=json.loads((root/'configs/activity_v1.json').read_text());_,_,_,manifest=provenance(root,cfg)
    rows,_,xy,hashes,_=load_partition(root,manifest,'Testing',list(UNION))
    assert rows==json.loads((base/'Testing_selection.json').read_text())['rows']
    expected=json.loads((base/'Testing_selection.json').read_text())['data_hashes'];assert hashes==expected
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(4,2,figsize=(11,18));index={r['window_id']:i for i,r in enumerate(rows)}
    for ax,case in zip(axes.flat,cases):
        meta=case['metadata'];x=xy[index[meta['window_id']]].numpy()
        for obj in range(11):
            color='#2864a5' if obj<5 else '#d77b26' if obj<10 else '#171717'
            ax.plot(x[:,obj,0],x[:,obj,1],color=color,alpha=.7 if obj<10 else 1,linewidth=1 if obj<10 else 2)
            ax.scatter(x[0,obj,0],x[0,obj,1],color=color,s=12,marker='o');ax.scatter(x[-1,obj,0],x[-1,obj,1],color=color,s=22,marker='x')
            if obj<10:ax.annotate(('A' if obj<5 else 'D')+str(obj+1 if obj<5 else obj-4),(x[-1,obj,0],x[-1,obj,1]),fontsize=6)
        abbr=lambda vals:'/'.join('P' if n==0 else 'H' for n in vals)
        ax.set_title(f"Window {meta['window_id']} · game {meta['game_id']} · provider {meta['kind']}\nNETS {abbr(case['NETS_predictions'])} | ours {abbr(case['ours_predictions'])}",fontsize=9)
        ax.set_xlabel('x (feet)');ax.set_ylabel('y (feet)');ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.2)
        ax.text(.01,.01,case['review_group'].replace('_',' '),transform=ax.transAxes,fontsize=6,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
    for ax in list(axes.flat)[len(cases):]:ax.axis('off')
    fig.legend(handles=[Line2D([0],[0],color='#2864a5',label='Offense'),Line2D([0],[0],color='#d77b26',label='Defense'),Line2D([0],[0],color='#171717',label='Ball')],loc='upper center',ncol=3,bbox_to_anchor=(.5,.955))
    fig.suptitle('Fixed review shortlist: 17 observed positions (1.92 s), circle=start, x=end\nP=picks, H=handoffs; prediction order=seeds42/7/123. Provider labels are not adjudicated.',fontsize=11,y=.995)
    fig.tight_layout(rect=(0,0,1,.925));fig.savefig(dest/'scene_review_candidates.png',dpi=160);fig.savefig(dest/'scene_review_candidates.pdf');plt.close(fig)
    for path,h in hashes.items():assert file_hash(root/path)==h
    (dest/'scene_review_receipt.json').write_text(json.dumps({'cases_rendered':len(cases),'method':'Fixed saved shortlist, existing processedTestingcoordinates, no models/labelchanges','processed_data_hashes':hashes,'matches_original_Testing_selection':True,'frames':list(UNION),'LLM_forwards':0,'optimizer_steps':0,'manual_label_adjudication_performed':False},indent=2)+'\n')


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
