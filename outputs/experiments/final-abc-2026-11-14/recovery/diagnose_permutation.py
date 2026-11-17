import copy
import json
from pathlib import Path

import torch

from src.data.temporal_team import temporal_windows, pool_context
from src.models.activity_finetuning import load_trainable_encoder
from src.models.activity_three_ball import three_ball_features
from src.models.language_v2 import load_frozen_v2_language
from src.models.temporal_team_language import TemporalTeamProjector, scaled_groups
from src.training.final_abc_common import config, locations, read, write, verify_preparation


def run():
    root = Path.cwd()
    suite, output, _ = locations(root)
    verify_preparation(root)
    cfg = config(root)
    torch.set_num_threads(2)
    data = torch.load(root / read(output / 'preparation.json')['data_cache'], map_location='cpu', weights_only=True)
    observed = data['inputs']['Training'][:16]
    permutation = [1, 2, 3, 4, 0, 6, 7, 8, 9, 5, 10]
    inverse = torch.tensor(permutation).argsort()
    encoder = load_trainable_encoder(root / cfg['encoder_path'], 'mps').eval()
    projector = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to('mps').eval()
    projector.load_state_dict(torch.load(root / cfg['shuffled_alignment_path'], map_location='cpu', weights_only=True)['projector_state'])
    interface = {**read(root / 'configs/activity_v1.json'), **read(root / 'configs/activity_temporal_team_finetuning.json')['temporal_interface']}
    tokenizer, llm, _ = load_frozen_v2_language(root, 'mps')
    versions = [parameter._version for parameter in llm.parameters()]

    def stages(current_encoder, current_projector, values):
        context = current_encoder(temporal_windows(values).reshape(len(values) * 3, 10, 11, 2))['context'].reshape(len(values), 3, 11, 96)
        groups = scaled_groups(pool_context(context).reshape(len(values), 9, 96))
        return context, groups, current_projector(groups)

    records = []
    with torch.no_grad():
        for start in range(0, 16, 4):
            original = observed[start:start + 4].to('mps')
            changed = original[:, :, permutation]
            reference = stages(encoder, projector, original)
            transformed = stages(encoder, projector, changed)
            aligned_context = transformed[0][:, :, inverse.to('mps')]
            upstream = {}
            for name, left, right in [('context', aligned_context, reference[0]), ('scaled_groups', transformed[1], reference[1]), ('projected', transformed[2], reference[2])]:
                torch.testing.assert_close(left, right, atol=1e-4, rtol=1e-4)
                upstream[name] = float((left - right).abs().max())
            features = three_ball_features(encoder, projector, llm, tokenizer, original, interface)
            permuted = three_ball_features(encoder, projector, llm, tokenizer, changed, interface)
            repeated = three_ball_features(encoder, projector, llm, tokenizer, original, interface)
            torch.testing.assert_close(permuted, features, atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(repeated, features, atol=0, rtol=0)
            delta = (permuted - features).abs()
            record = {'Training_indices': list(range(start, start + 4)), 'upstream_max_deltas': upstream,
                      'Qwen_hidden_max_absolute_delta': float(delta.max()),
                      'Qwen_hidden_RMS_delta': float(delta.square().mean().sqrt()),
                      'elements_outside_original_1e4_tolerance': int((delta > 1e-4 + 1e-4 * features.abs()).sum()),
                      'repeated_identical_input_max_delta': float((repeated - features).abs().max())}
            records.append(record)
            print(json.dumps(record), flush=True)
        cpu_encoder = copy.deepcopy(encoder).to('cpu').double().eval()
        cpu_projector = copy.deepcopy(projector).to('cpu').double().eval()
        original = observed[:4].double()
        reference = stages(cpu_encoder, cpu_projector, original)
        changed = stages(cpu_encoder, cpu_projector, original[:, :, permutation])
        cpu_deltas = {}
        for name, left, right in [('context', changed[0][:, :, inverse], reference[0]), ('scaled_groups', changed[1], reference[1]), ('projected', changed[2], reference[2])]:
            torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-10)
            cpu_deltas[name] = float((left - right).abs().max())
    assert versions == [parameter._version for parameter in llm.parameters()]
    verify_preparation(root)
    report = {'status': 'PASS', 'Training_only_scenes': 16, 'new_Testing_access': False,
              'optimizer_steps': 0, 'cpu_float64_structural_max_deltas': cpu_deltas,
              'batches': records, 'frozen_weights_and_original_source_locks': 'PASS',
              'interpretation': 'Permutation is structurally invariant; float32 encoder/pooling rounding is amplified by frozen Qwen. The strict 1e-4 check belongs before Qwen, with the existing 2e-3 feature-parity tolerance after Qwen.'}
    write(suite / 'recovery/permutation_diagnosis.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    run()
