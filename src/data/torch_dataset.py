"""Load one saved game partition into compact float32 PyTorch tensors."""
import gzip
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from .movement_pairs import file_hash


class MovementDataset(Dataset):
    def __init__(self, root, partition="Training", horizon=10):
        self.root, self.partition, self.horizon = Path(root), partition, horizon
        manifest_path = self.root / "data/processed/nets_movement_v1/manifest.json"
        self.manifest = json.loads(manifest_path.read_text())
        if partition not in ("Training", "Validation", "Testing") or str(horizon) not in self.manifest["totals"]:
            raise ValueError("Unknown partition or horizon")
        if self.manifest["audit_sha256"] != file_hash(self.root / "outputs/data_inspection/two_second_halfcourt_audit.json") or self.manifest["split_config_sha256"] != file_hash(self.root / "configs/data_preparation.json"):
            raise ValueError("Prepared data are stale: rebuild after audit/split changes")
        self.indices = {s["sample_id"]: s for s in self.manifest["samples"] if s["partition"] == partition and s["horizon"] == horizon}
        inputs, targets, self.sample_ids = [], [], []
        for game in self.manifest["games"]:
            if game["partition"] != partition:
                continue
            path = manifest_path.parent / f"{game['game_id']}.h{horizon}.jsonl.gz"
            with gzip.open(path, "rt") as stream:
                for line in stream:
                    record = json.loads(line)
                    sample_id = record["sample_id"]
                    if sample_id not in self.indices:
                        raise ValueError("Record outside the selected partition manifest")
                    if record["roles"] != ["attacker"] * 5 + ["defender"] * 5 + ["ball"]:
                        raise ValueError("Unexpected role slots")
                    x = torch.tensor(record["input_xy"], dtype=torch.float32)
                    y = torch.tensor(record["target_velocity"], dtype=torch.float32)
                    if x.shape != (10, 11, 2) or y.shape != (horizon, 11, 2) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                        raise ValueError("Invalid model input/target")
                    inputs.append(x)
                    targets.append(y)
                    self.sample_ids.append(sample_id)
        if len(set(self.sample_ids)) != len(self.sample_ids) or set(self.sample_ids) != set(self.indices):
            raise ValueError("Duplicate or missing samples")
        self.inputs, self.targets = torch.stack(inputs), torch.stack(targets)

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        # Source identity is for traceability; model.forward receives only input.
        return {"input": self.inputs[index], "target": self.targets[index], "sample_id": self.sample_ids[index]}


def make_loader(dataset, batch_size=32, seed=42):
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=dataset.partition == "Training", num_workers=0,
                      generator=torch.Generator().manual_seed(seed), drop_last=False)
