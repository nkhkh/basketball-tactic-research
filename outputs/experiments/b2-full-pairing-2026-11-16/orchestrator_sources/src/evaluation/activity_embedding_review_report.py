"""Render saved-only embedding geometry diagnostics; never runs a model."""
from pathlib import Path
import json,csv
from src.evaluation.activity_embedding_retention import NAME,write


def render(root):
    root=Path(root);base=root/'outputs/classification'/NAME/'diagnostics'
    a=json.loads((base/'embedding_retention_train_cv/results.json').read_text())
    b=json.loads((base/'embedding_token_readouts/results.json').read_text())
    c=json.loads((base/'embedding_readout_width/results.json').read_text())
    for d in ['embedding_retention','embedding_retention_train_cv','embedding_token_readouts','embedding_readout_width']:
        assert json.loads((base/d/'verification.json').read_text())['status']=='PASS'
    rows=[]
    for source,data in [('stage_review',a),('token_review',b),('width_control',c)]:
        for r in data:
            for kernel,v in r['readouts'].items():
                m=v['Validation'];null=v['permuted_Validation']
                rows.append({'source':source,'model':r['model'],'stage':r['stage'],'kernel':kernel,'width':r['feature_width'],
                    'near_ball_distance_R2':m['nearest_two_ball_distances_ft']['R2_mean'],
                    'near_ball_distance_MAE_ft':m['nearest_two_ball_distances_ft']['MAE_ft'],
                    'near_ball_distance_permuted_R2':null['nearest_two_ball_distances_ft']['R2_mean'],
                    'centroid_distance_R2':m['ball_team_centroid_distances_ft']['R2_mean'],
                    'within_window_near_distance_change_R2':m['within_window_nearest_two_distance_change_ft']['R2_mean'],
                    'nearest_identity_change_AUC':m['any_nearest_attacker_change_17points']['ROC_AUC'],
                    'nearest_identity_change_BACC':m['any_nearest_attacker_change_17points']['balanced_accuracy'],
                    'nearest_identity_change_permuted_AUC':null['any_nearest_attacker_change_17points']['ROC_AUC']})
    target=base/'embedding_review_summary.csv'
    with target.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    by={(r['source'],r['model'],r['stage'],r['kernel']):r for r in rows}
    def table(models,stages,source,kernel='linear'):
        out='| Model | Stage | Near-ball distance R² | Centroid distance R² | Nearest-attacker change AUC |\n|---|---|---:|---:|---:|\n'
        for model in models:
            for stage in stages:
                r=by[(source,model,stage,kernel)]
                out+=f"|{model}|{stage}|{r['near_ball_distance_R2']:.3f}|{r['centroid_distance_R2']:.3f}|{r['nearest_identity_change_AUC']:.3f}|\n"
        return out
    models=['original_alignment','ours_seed42','ours_seed7','ours_seed123']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#5a697c','#196fb0','#20845f','#c06833']
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    stages=['context_before_pool','team_ball_pool','projected_9tokens','Qwen_last_input']
    labels=['Individual context','Team + Ball','9 projected tokens','Qwen last input']
    for model,c in zip(models,colors):
        r=[by['stage_review',model,s,'linear'] for s in stages]
        axes[0].plot(labels,[v['near_ball_distance_R2'] for v in r],marker='o',label=model,color=c)
        axes[1].plot(labels,[v['nearest_identity_change_AUC'] for v in r],marker='o',label=model,color=c)
    axes[0].set_ylabel('Validation distance recovery R²');axes[1].set_ylabel('Validation cue recovery ROC-AUC')
    axes[0].axhline(0,c='gray',lw=.8);axes[1].axhline(.5,c='gray',ls='--',lw=.8)
    for ax in axes:ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=17)
    axes[0].legend(fontsize=8);fig.suptitle('Frozen embedding review: readout strength selected on Training games only\nGeometry recovery, not pick/handoff classification accuracy',fontsize=11)
    fig.tight_layout();fig.savefig(base/'embedding_retention_stages.png',dpi=160);fig.savefig(base/'embedding_retention_stages.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    stages=['last_input_replay','nine_vector_hidden_concat','three_ball_hidden_concat','last_ball_hidden','mean_nine_vector_hidden','layer14_last_input','layer21_last_input']
    labels=['Last input','9 token concat','3 Ball concat','Last Ball','9 token mean','Layer14 last','Layer21 last']
    for model,c in zip(models,colors):
        r=[by['token_review',model,s,'linear'] for s in stages]
        axes[0].plot(labels,[v['near_ball_distance_R2'] for v in r],marker='o',label=model,color=c)
        axes[1].plot(labels,[v['nearest_identity_change_AUC'] for v in r],marker='o',label=model,color=c)
    axes[0].set_ylabel('Validation distance recovery R²');axes[1].set_ylabel('Validation cue recovery ROC-AUC')
    for ax in axes:ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=26)
    axes[0].legend(fontsize=8);fig.suptitle('Where to read Qwen: frozen geometry probes\nConcat changes width; results do not establish activity gains',fontsize=11)
    fig.tight_layout();fig.savefig(base/'embedding_token_readouts.png',dpi=160);fig.savefig(base/'embedding_token_readouts.pdf');plt.close(fig)
    text='''# Frozen embedding review — 1 November

This review measures whether existing embeddings allow simple readouts to recover coordinate-derived ball/player relationships. All original research-model weights remain fixed. **These are not new pick/handoff classification accuracies.**

## Main findings

Team pooling is **not supported as the main point of failure** by these recovery probes. The pooled representations perform better than flattened individual contexts on the measured invariant scene targets. Precise local geometry is weakly recoverable even before Qwen, and is less recoverable from the single final Qwen readout than from the nine projected inputs. A coarse nearest-attacker-change cue often survives. The token-readout comparison below checks whether keeping more Qwen positions helps; none has been promoted or used to train a new activity model.

## What was run

- Original trajectory encoder277 + alignment-only B projector, plus all six selected 100%-label models: NETS and ours, seeds 42/7/123.
- 565 Training scenes from 6 games;184 Validation scenes from 2 different games. Testing was not loaded by these diagnostics.
- 31 stage/control representations, then 28 Qwen readouts across the 4 language checkpoints.
- Targets calculated only from the 17 actual input timestamps: sorted nearest-two/other-three attacker distances to the ball at each window's endpoints; nearest defender distances; separation of the two attackers nearest the ball; team-centroid distances; within-window nearest-distance changes; five nearest-attacker continuity indicators. No new activity labels supplied to the probes.
- Linear and nonlinearRBF kernel ridge readouts. Six leave-one-Training-game-out folds choose regularization per target family; all normalization and kernel bandwidth are fitted inside each fold. Refit on565 Training, measure184 Validation. Alpha grid 1e-6…0.1, no Validation-based hyperparameter selection.
- A deterministic Training-target permutation control, plus explicit-target positive control. Positive-control linear distance R² rounds to 1.000 and cueAUC to 1.000. All saved probe metrics independently replayed; three targeted tests passed.

Upstream activity-adapted checkpoints already used all 565 Training activity labels: the six game folds hold out scenes only from the diagnostic readout fit, not from upstream encoder learning. The 184 Validation scenes were also previously used to select those upstream checkpoints, so this is reused development analysis, not a fresh generalization guarantee.

An important probe limitation: the raw-coordinate inputs contain enough information to calculate the targets exactly, yet the chosen linear/RBF readouts recover their sorted nearest-distance targets poorly (R² about -0.003/-0.006). Thus **poor probe recovery is not proof of missing information**. Comparisons below concern ease of recovery by these readouts. The explicit-target positive control checks numerical fitting, not whether the probe can calculate Euclidean distances and sorting from arbitrary coordinates.

The earlier fixed-strength exploratory run is preserved under `diagnostics/embedding_retention`. It showed excessive shrinkage/strength sensitivity, motivating the Training-game-CV follow-up. The follow-up is **not blind to those earlier Validation results**; it remains exploratory development analysis.

## How to read the scores

**Distance R²** measures how much endpoint-distance variation the probe predicts on Validation:1 is perfect;0 matches a Validation-mean baseline; negative is worse. It is not an accuracy percentage. The local-distance group includes both nearest and second-nearest attacker, all three windows and both endpoints (12 targets).

**Nearest-attacker change AUC** measures whether the probe ranks scenes with any nearest-attacker change above scenes without one:0.5 is chance ranking;1 is perfect. Training has177/565change scenes; Validation63/184. This is not a verified ball-possession transfer or handoff target. Ordinary passes also change nearest identity.

Linear results are the declared main readable view; RBF results and null controls are retained in the CSV and JSON rather than selecting whichever kernel looks best.

## Stage comparison: original and three language seeds

'''
    text+=table(models,['context_before_pool','team_ball_pool','projected_9tokens','Qwen_last_input'],'stage_review')
    text+='\n![Frozen stage recovery](outputs/classification/'+NAME+'/diagnostics/embedding_retention_stages.png)\n\n'
    text+='''The projection MLP does not cause an obvious collapse: local-distance recovery remains close to the pooled input. After Qwen, precise-distance recovery drops across all four language checkpoints in both linear and RBF probes. However, the coarse change cue does not decline uniformly: seed 42 retains strong cue ranking, and a nonlinear readout can recover more of it in the original alignment. A lower recovery score is a limitation of this family of probes, not a proof that information is absent.

## NETS pooled endpoint

'''
    text+=table(['nets_seed42','nets_seed7','nets_seed123'],['team_ball_pool'],'stage_review')
    text+='''
NETS and ours have broadly similar pooled geometric recovery. This is not an isolated language-alignment benefit: our selected encoder has also undergone supervised activity adaptation, and NETS uses a different downstream classifier. No random-unaligned-Qwen control has been run here.

## Qwen token positions and layers

'''
    text+=table(models,stages,'token_review')
    text+='\n![Qwen readout recovery](outputs/classification/'+NAME+'/diagnostics/embedding_token_readouts.png)\n\n'
    text+='''The three-Ball concatenation improves the measured nearest-two-distance R² over the current last-input embedding in all four language checkpoints (including the alignment-only start). Nine-vector concatenation also improves three seeds substantially or approximately ties seed7. Middle-layer14 improves three of four, so it is not a universal winner. On the coarse change cue, the best readout depends on checkpoint and kernel.

The final-layer vector-position outputs are contextual Qwen states at the nine injected vectors, not raw MLP outputs. Because Qwen is causal, earlier vector positions do not see later windows. Concatenation increases width 2048 to 18432, and three Ball outputs to 6144; benefits cannot be attributed solely to a better semantic readout at equal capacity. Middle-layer readouts keep 2048 dimensions but use different transformations. These comparisons measure geometry recovery only.

## Same-width follow-up controls

All four following controls have2048features: mean of three contextual Ball outputs; a fixed seededGaussian projection of the three Ball outputs; a fixed projection of all nine Qwen outputs; and a fixed projection of all nine pre-Qwen MLP outputs. They are additional posthoc diagnostics after inspecting the token results. The matrices are never fitted and are shared across models/partitions. These controls require no new Qwen forwards.

'''
    text+=table(models,['mean_three_ball_hidden_2048','random_project_three_ball_hidden_2048','random_project_nine_hidden_2048','random_project_nine_MLP_inputs_2048'],'width_control')
    text+='''
The fixed2048-dimensional pre-Qwen projection has better nearest-distance recovery than the current2048-dimensional Qwen last-input embedding in all four checkpoints. Thus output width alone does not explain that particular gap. Three-Ball projected-to2048 improves three of four; the simple three-Ball mean improves the coarse change-cue AUC in all four under the linear probe. These are one fixed random projection each, not repeated projection seeds or equal-complexity proof.

## Practical decision

Keep the current pooling and trained MLP as the baseline. The most directly supported representation candidate is **three contextual Ball outputs concatenated in Earlier/Middle/Later order**, alongside the current last-input reference. Each Ball output already attends to its window's Offense/Defense vectors and earlier context. This preserves6144output dimensions and explicit window slots; it requires a fresh6144-to2activity head for a proper classification comparison, not a fresh alignment MLP. Nine-token concatenation preserves all groups at18432dimensions and is a second candidate; no classification winner is declared. The2048-dimensional three-Ball mean is a useful capacity control but averages the window outputs.

Do not replace a saved production/research checkpoint based on these diagnostic scores. The existing last-input embedding still preserves coarse useful cues and can outperform some alternatives on individual seeds. This review was authorized and completed; **no new activity-classification training was launched**.

## What we can and cannot conclude

The evidence does not justify rebuilding team pooling or declaring a corrupted encoder. It does justify treating the single Qwen readout as a candidate bottleneck for detailed geometry, while retaining the successfully learned collective representation. A nearest-attacker-change cue alone is insufficient to establish screen/handoff mechanics, and precise-distance recovery is not synonymous with classification quality.

Seed 123 does not show a uniform feature collapse: its pooled/projected local geometry is comparable to the other seeds. Its final cue ranking is lower than seeds 42/7 in these linear probes, but seed 7 has the best local-distance recovery while seed 42 has the strongest prior activity result. Therefore this diagnostic does not establish the cause of seed 123's Testing decline.

No architecture, input, checkpoint, activity head, label, test threshold or published result was changed. No activity-classification gain from alternative readouts is claimed. All selections here use only existing development Training/Validation; fresh confirmation and the separate no-alignment causal control remain necessary for stronger paper claims.

## Artifacts and reproducibility

`diagnostics/embedding_review_summary.csv` includes all linear/RBF results and null controls. The four subdirectories retain protocols, full results, source archives, hashes, completion and verification receipts. Large probe coefficients, predictions and extracted feature caches are under ignored `outputs/checkpoints/classification/` paths.

Reproduce using `src.evaluation.activity_embedding_retention`, then `src.evaluation.activity_embedding_retention_cv`, then `src.evaluation.activity_embedding_token_readouts` and `src.evaluation.activity_embedding_readout_width`; completed runs refuse overwrite. Re-render this report with `src.evaluation.activity_embedding_review_report`. No runtime training source or locked experiment configuration was edited.
'''
    (root/'EMBEDDING_RELATIONSHIP_REVIEW.md').write_text(text)
    write(base/'embedding_review_report_verification.json',{'status':'PASS','rows_in_summary':len(rows),'all_four_run_verifications_PASS':True,'render_only':True})


if __name__=='__main__':render(Path(__file__).resolve().parents[2])
