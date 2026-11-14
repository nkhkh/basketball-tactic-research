"""Plot saved classification reports; no inference, fitting or Testing rerun."""
import json
from pathlib import Path
import tempfile
import os
import torch
from src.data.movement_pairs import file_hash


def run(root):
    folder=root/'outputs/classification/activity-v1-2026-10-25'
    train=json.loads((folder/'training_results.json').read_text())
    test=json.loads((folder/'testing_results.json').read_text())
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='basketball-activity-mpl-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names=list(train['results'])
    labels={'qwen_v1':'Qwen + V1','qwen_random_connector':'Qwen + random MLP',
        'movement_team_sum':'Movement team sums','movement_nets_pool':'Movement + ball pooling',
        'projected_v1_team_sum':'V1 projected team sums','geometry':'Simple geometry',
        'qwen_v1_shuffled_labels':'Shuffled Training labels','majority':'Majority'}
    x=np.arange(len(names))
    fig=plt.figure(figsize=(14,10),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1.4,1])
    ax=fig.add_subplot(grid[0,:])
    for shift,partition,report,color in [(-.19,'Validation',train,'#2563eb'),(.19,'Testing',test,'#0f766e')]:
        values=[100*(report['results'][n][partition] if partition=='Validation' else report['results'][n])['balanced_accuracy'] for n in names]
        bars=ax.bar(x+shift,values,width=.36,label=partition,color=color)
        ax.bar_label(bars,fmt='%.1f',fontsize=9,padding=3)
    ax.axhline(50,color='#64748b',linestyle='--',linewidth=1,label='Constant-class baseline')
    ax.set(ylim=(0,105),ylabel='Balanced accuracy (%)',title='First V1 activity classification — fixed heads, same labeled scenes',
        xticks=x,xticklabels=[labels[n] for n in names])
    ax.tick_params(axis='x',labelrotation=22); ax.legend(loc='lower right'); ax.grid(axis='y',alpha=.15)
    for column,partition,result in [(0,'Validation',train['results']['qwen_v1']['Validation']),(1,'Testing',test['results']['qwen_v1'])]:
        ax=fig.add_subplot(grid[1,column]);matrix=np.array(result['confusion_matrix'])
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=matrix.max())
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=18,color='white' if matrix[i,j]>matrix.max()/2 else '#0f172a')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Picks','Handoffs'],yticklabels=['Picks','Handoffs'],
            xlabel='Predicted class',ylabel='Actual class',title=f'Qwen + V1: {partition} (n={result["samples"]})')
    fig.suptitle('Frozen encoder + frozen V1 MLP + frozen Qwen; only activity heads trained',fontsize=14)
    fig.savefig(folder/'summary.png',dpi=160);plt.close(fig)
    saved=root/'outputs/checkpoints/classification/activity-v1-2026-10-25'
    bundle=torch.load(saved/'classifiers.pt',map_location='cpu',weights_only=True)
    assert file_hash(saved/'classifiers.pt')==train['classifier_bundle_sha256']==test['classifier_bundle_sha256']
    primary=saved/'v1_activity_classifier.pt'
    if not primary.exists():
        torch.save({'format':'linear_classifier_on_frozen_qwen_last_input_hidden_v1',
            'state':bundle['classifiers']['qwen_v1']['state'],'classes':train['config']['classes'],
            'input_dimension':1024,'trainable_parameters':2050,'config':train['config'],
            'backbone_provenance':train['evidence'],'source_classifier_bundle_sha256':train['classifier_bundle_sha256'],
            'status':'first evaluated candidate; no language advantage over movement/geometry baselines'},primary)
    restored=torch.load(primary,map_location='cpu',weights_only=True)
    for key,value in bundle['classifiers']['qwen_v1']['state'].items():
        torch.testing.assert_close(restored['state'][key],value,atol=0,rtol=0)
    combined_counts={**train['counts'],**test['counts']}
    summary={name:{'Training':train['results'][name]['Training'],
        'Validation':train['results'][name]['Validation'],'Testing':test['results'][name]} for name in names}
    report={'status':'first_V1_classification_run_complete','counts':combined_counts,'results':summary,
        'primary_classifier':str(primary.relative_to(root)),'primary_classifier_sha256':file_hash(primary),
        'training_report_sha256':file_hash(folder/'training_results.json'),
        'testing_report_sha256':file_hash(folder/'testing_results.json'),
        'verification_sha256':file_hash(folder/'verification.json'),
        'primary_readout':'Last input token final Qwen hidden state; fixed instruction, no generation; only2050head parameters learned',
        'source_v1_preserved':True,'V2_trained':False,'direct_LLM_activity_generation_evaluated':False,
        'interpretation':'Data sufficient for first closed two-class run. Qwen+V1 has100%Training,64.0%Validation,60.6%Testing balanced accuracy. Generalization gap and weaker-than-movement/geometry scores do not support a downstream language advantage. Beats single random-connector and shuffled-label controls descriptively; no significance claim. Projected features before Qwen have strongerTesting74.7% but lowerValidation65.6% than movement+ball70.3%, so do not select a winner or claim consistent alignment benefit from Testing alone.',
        'testing_policy':'Once after immutable heads were saved; no refitting or test-driven selection. Testing now explicitly exposed for activity classification too.',
        'duration_seconds':{'training_and_validation':train['duration_seconds'],'testing':test['duration_seconds']},
        'report_assembler_sha256':file_hash(Path(__file__))}
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    readiness=json.loads((folder/'data_readiness.json').read_text())
    readiness.update(counts=combined_counts,quality={**train['evidence']['quality'],**test['evidence']['quality']},
        total_selected=927,all_three_partitions_checked=True)
    (folder/'data_readiness.json').write_text(json.dumps(readiness,indent=2)+'\n')
    return str(folder/'summary.png')


if __name__=='__main__':
    print(run(Path(__file__).resolve().parents[2]))
