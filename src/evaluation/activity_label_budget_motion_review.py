"""Reproduce post-hoc motion-review sheets from saved predictions and coordinates. No model forwards."""
import json,gzip
from pathlib import Path
import torch,numpy as np
root=Path(__file__).resolve().parents[2]; name='activity-nets-language-label-budget-2026-11-01'
p=root/'outputs/checkpoints/classification'/name/'fits'
fits={(m,s):torch.load(p/f'{m}-seed{s}-pct100/Testing.pt',map_location='cpu',weights_only=True) for m in ['nets','ours'] for s in [42,7,123]}
rows=fits['ours',42]['rows']; y=fits['ours',42]['labels'].numpy(); preds=np.stack([f['predictions'].numpy() for f in fits.values()]); wrong=preds!=y
print('union errors',wrong.any(0).sum(),'shared',wrong.all(0).sum())
print('ours42 errors',[(r['window_id'],r['kind']) for r,b in zip(rows,wrong[3]) if b])
dest=root/'outputs/classification'/name/'diagnostics'/'motion_review';dest.mkdir(exist_ok=True)
from src.data.movement_pairs import file_hash
source_hashes={}
for (m,seed), fit in fits.items():
 checkpoint=p/f'{m}-seed{seed}-pct100/Testing.pt'
 expected=json.loads((root/'outputs/classification'/name/'fits'/f'{m}-seed{seed}-pct100/Testing.json').read_text())['evaluation_sha256']
 assert file_hash(checkpoint)==expected
 source_hashes[str(checkpoint.relative_to(root))]=expected
records={}
for game in ['188630','191313']:
 data_path=root/f'data/processed/two_second_v1/{game}.jsonl.gz'
 source_hashes[str(data_path.relative_to(root))]=file_hash(data_path)
 with gzip.open(data_path,'rt') as f:
  for line in f:
   rec=json.loads(line);records[rec['window_id']]=rec
shared=[i for i in range(len(rows)) if wrong[:,i].all()]
other=[i for i in range(len(rows)) if wrong[3,i] and i not in shared]
reg=[i for i in range(len(rows)) if not wrong[3,i] and wrong[5,i]]
remaining=[i for i in range(len(rows)) if wrong[:,i].any() and i not in shared+other+reg]
order=shared+other+reg+remaining
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
review=[]
for i in range(len(rows)):
 r=rows[i];rec=records[r['window_id']];x=np.array(rec['xy']);ball=x[:,10];d=np.linalg.norm(x[:,:5]-ball[:,None],axis=2); near=d.argmin(1)
 # purely geometric proximity, never possession/contact inference.
 runs=[]
 for t,n in enumerate(near):
  if not runs or runs[-1]['slot']!=int(n):runs.append({'slot':int(n),'jersey':rec['jerseys'][n],'start':t,'end':t})
  else:runs[-1]['end']=t
 pair=np.linalg.norm(x[:,:5,None]-x[:,None,:5],axis=3);pair[:,np.arange(5),np.arange(5)]=np.inf
 review.append({'metadata':r,'jerseys':rec['jerseys'],'predictions':preds[:,i].tolist(),'wrong':wrong[:,i].tolist(),'nearest_attacker_slots_at_model_timestamps':near[:49:3].tolist(),'ball_nearest_attacker_runs':runs,'ball_nearest_distance_start_center_end_ft':d.min(1)[[0,25,50]].tolist(),'min_attacker_pair_distance_ft':float(pair.min()),'ball_path_ft':float(np.linalg.norm(np.diff(ball,axis=0),axis=1).sum()),'ball_displacement_ft':float(np.linalg.norm(ball[-1]-ball[0])),'ball_detected_count':sum(bool(a[10]) for a in rec['detected'])})
for page,first in enumerate(range(0,len(order),4)):
 fig,axes=plt.subplots(4,3,figsize=(15,14))
 for ri in range(4):
  if first+ri>=len(order):
   for ax in axes[ri]:ax.axis('off')
   continue
  i=order[first+ri];r=rows[i];rec=records[r['window_id']];x=np.array(rec['xy'])
  group='ALL SIX WRONG' if i in shared else 'OURS42 WRONG' if i in other else '42 RIGHT / 123 WRONG' if i in reg else 'OTHER MODEL ERROR'
  for col,t in enumerate([0,25,50]):
   ax=axes[ri,col]
   for k in range(11):
    c='#1764b4' if k<5 else '#c43b35' if k<10 else '#b07800'
    ax.plot(x[:t+1,k,0],x[:t+1,k,1],color=c,lw=1.2 if k<10 else 2,alpha=.65)
    ax.scatter(*x[t,k],color=c,s=30 if k<10 else 65,marker='o' if k<10 else '*',zorder=3)
    if k<10:ax.annotate(str(rec['jerseys'][k]),x[t,k],xytext=(3,3),textcoords='offset points',fontsize=8,color=c)
   ax.set_xlim(-49,2);ax.set_ylim(-27,27);ax.set_aspect('equal');ax.grid(alpha=.2);ax.set_title(f"{r['window_id']} | {r['kind']} | t={t/25:.2f}s",fontsize=10)
   if col==0:ax.set_ylabel(f"{group}\nGame {r['game_id']} · P{r['period']}\nNETS {''.join('H' if v else 'P' for v in preds[:3,i])} / ours {''.join('H' if v else 'P' for v in preds[3:,i])}",fontsize=9)
 fig.suptitle(f'Full-budget error review · page {page+1} · offense blue / defense red / ball gold\nThree ordered snapshots with trails; jersey labels. P/H predictions in seed42/7/123 order. Not video or label adjudication.',fontsize=12)
 fig.tight_layout(rect=(0,0,1,.95));fig.savefig(dest/f'page_{page+1:02d}.png',dpi=120);plt.close(fig)
(dest/'inventory.json').write_text(json.dumps({'scope':'All178Testing scenes; union of errors among six fixed100percent models visualized. Exploratory geometry, not possession/contact labels.','prediction_order':['nets42','nets7','nets123','ours42','ours7','ours123'],'plot_window_order':[rows[i]['window_id'] for i in order],'cases':review},indent=2)+'\n')
print('pages', (len(order)+3)//4, 'output',dest)

for path, expected in source_hashes.items():
 assert file_hash(root/path)==expected
(dest/'verification.json').write_text(json.dumps({'status':'PASS','saved_prediction_hashes_match_original_Testing_receipts':True,'sources_unchanged_after_reading':True,'source_hashes':source_hashes,'optimizer_steps':0,'LLM_forwards':0,'labels_changed':0,'visualization_count':len(order),'total_Testing_cases':len(rows),'sampling':'Three snapshots at offsets0/25/50 with all preceding raw51-frame trails; actual model offsets0/3/.../48 separately recorded','scope':'Exploratory post-hoc review, not expert possession/contact adjudication'},indent=2)+'\n')
