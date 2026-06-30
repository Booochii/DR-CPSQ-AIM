import json
import os
import random
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from network.model_v2 import PlanarEncoder
from training import train_v2_crackle_freq_time_fusion as data
from training import train_v2_separate as split_base
from training.train_v2 import compute_metrics
from training.train_v2_crackle import save_frequency_fusion


SINGLE_CLEAN = os.environ.get(
    "CRACKLE_SINGLE_CSV",
    "4cm/scan2/processed/Clean_4cm_crackle_single_with_scan2.csv",
)
DUAL_CLEAN = os.environ.get(
    "CRACKLE_DUAL_CSV",
    "4cm/scan2/processed/Clean_4cm_crackle_dual_with_scan2.csv",
)
EXTERNAL_SINGLE_TEST = os.environ.get(
    "CRACKLE_TEST_SINGLE_CSV",
    "4cm/Clean_4cm_crackle_test_single.csv",
)
OUTPUT_ROOT = Path(os.environ.get("REVIEW_OUTPUT_ROOT", "outputs_v2/computer_review"))
CHECKPOINT_ROOT = Path(os.environ.get("REVIEW_CHECKPOINT_ROOT", "checkpoints/computer_review"))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def case_table(single_csv, dual_csv):
    single = pd.read_csv(single_csv)[["Source_X", "Source_Y", "Source_Z"]].drop_duplicates()
    single["case_key"] = single.apply(lambda r: split_base._case_key(r, False), axis=1)
    single["n_sources"] = 1
    dual_cols = ["Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
    dual = pd.read_csv(dual_csv)[dual_cols].drop_duplicates()
    dual["case_key"] = dual.apply(lambda r: split_base._case_key(r, True), axis=1)
    dual["n_sources"] = 2
    return pd.concat(
        [single[["case_key", "n_sources"]], dual[["case_key", "n_sources"]]],
        ignore_index=True,
    )


def split_cases(seed, cv_fold):
    cases = case_table(SINGLE_CLEAN, DUAL_CLEAN)
    if cv_fold < 0:
        train, temp = train_test_split(
            cases,
            test_size=0.30,
            random_state=seed,
            stratify=cases["n_sources"],
        )
        val, test = train_test_split(
            temp,
            test_size=0.50,
            random_state=seed,
            stratify=temp["n_sources"],
        )
    else:
        fold_seed = int(os.environ.get("REVIEW_CV_SEED", "42"))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_seed)
        folds = list(skf.split(cases, cases["n_sources"]))
        if cv_fold >= len(folds):
            raise ValueError("REVIEW_CV_FOLD must be -1 or in [0, 4]")
        remain_idx, test_idx = folds[cv_fold]
        remain = cases.iloc[remain_idx].reset_index(drop=True)
        test = cases.iloc[test_idx].reset_index(drop=True)
        train, val = train_test_split(
            remain,
            test_size=0.15,
            random_state=seed,
            stratify=remain["n_sources"],
        )
    return set(train.case_key), set(val.case_key), set(test.case_key), cases


def attach_waveforms(keys, lookup, allow_missing=False):
    missing = [key for key in keys if key not in lookup]
    if missing and not allow_missing:
        raise RuntimeError(f"Missing waveform cases: {len(missing)}; first={missing[0]}")
    if not lookup:
        raise RuntimeError("Waveform lookup is empty")
    template = np.zeros_like(next(iter(lookup.values())), dtype=np.float32)
    return np.stack([lookup.get(key, template) for key in keys]).astype(np.float32)


def make_loaders(batch_size, seed, cv_fold):
    train_cases, val_cases, test_cases, cases = split_cases(seed, cv_fold)

    x_train, y_train, n_train, k_train, train_meta = data.build_train_arrays(
        SINGLE_CLEAN, DUAL_CLEAN, train_cases, return_meta=True
    )
    x_val, y_val, n_val, k_val = data.build_train_arrays(
        SINGLE_CLEAN, DUAL_CLEAN, val_cases
    )
    x_test, y_test, n_test, k_test, test_meta = data.build_train_arrays(
        SINGLE_CLEAN, DUAL_CLEAN, test_cases, return_meta=True
    )
    x_ext, y_ext, n_ext, k_ext, ext_meta = data.build_single_external(
        EXTERNAL_SINGLE_TEST, return_meta=True
    )

    no_time = os.environ.get("REVIEW_VARIANT", "full") == "no_time"
    if no_time:
        sensor_coords = x_train[0, :, :3].astype(np.float32, copy=True)
        downsample = 0
        t_train = np.zeros((len(x_train), 48, 1), dtype=np.float32)
        t_val = np.zeros((len(x_val), 48, 1), dtype=np.float32)
        t_test = np.zeros((len(x_test), 48, 1), dtype=np.float32)
        t_ext = np.zeros((len(x_ext), 48, 1), dtype=np.float32)
    else:
        lookup, sensor_coords, downsample = data.build_waveform_lookup()
        if not np.allclose(x_train[0, :, :3], sensor_coords, atol=1e-5):
            raise RuntimeError("Frequency-domain and time-domain sensor order differ")
        t_train = attach_waveforms(k_train, lookup)
        t_val = attach_waveforms(k_val, lookup)
        t_test = attach_waveforms(k_test, lookup)
        t_ext = attach_waveforms(k_ext, lookup)

    raw_train = x_train.copy()
    raw_test = x_test.copy()
    x_train = data.normalize_acoustic_per_sample(x_train)
    x_val = data.normalize_acoustic_per_sample(x_val)
    x_test = data.normalize_acoustic_per_sample(x_test)
    x_ext = data.normalize_acoustic_per_sample(x_ext)

    scaler = StandardScaler()
    nf = x_train.shape[-1]
    x_train = scaler.fit_transform(x_train.reshape(-1, nf)).reshape(x_train.shape).astype(np.float32)
    x_val = scaler.transform(x_val.reshape(-1, nf)).reshape(x_val.shape).astype(np.float32)
    x_test = scaler.transform(x_test.reshape(-1, nf)).reshape(x_test.shape).astype(np.float32)
    x_ext = scaler.transform(x_ext.reshape(-1, nf)).reshape(x_ext.shape).astype(np.float32)

    generator = torch.Generator()
    generator.manual_seed(seed)
    def tensor_dataset(x_freq, x_time, targets, source_counts):
        return TensorDataset(
            torch.from_numpy(x_freq),
            torch.from_numpy(x_time),
            torch.from_numpy(targets.astype(np.float32)),
            torch.from_numpy(source_counts.astype(np.float32)),
        )

    train_dataset = tensor_dataset(x_train, t_train, y_train, n_train)
    if os.environ.get("REVIEW_DOMAIN_RANDOMIZATION", "0") == "1":
        from training.domain_randomization import DomainRandomizedDataset

        train_dataset = DomainRandomizedDataset(
            raw_x=raw_train,
            x_time=t_train,
            targets=y_train,
            source_counts=n_train,
            frequencies=train_meta["Frequency"].to_numpy(dtype=np.float32),
            scaler=scaler,
        )

    loaders = (
        DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        ),
        DataLoader(tensor_dataset(x_val, t_val, y_val, n_val), batch_size=batch_size),
        DataLoader(tensor_dataset(x_test, t_test, y_test, n_test), batch_size=batch_size),
        DataLoader(tensor_dataset(x_ext, t_ext, y_ext, n_ext), batch_size=batch_size),
    )
    metadata = {
        "train_cases": train_cases,
        "val_cases": val_cases,
        "test_cases": test_cases,
        "all_cases": cases,
        "test_meta": test_meta,
        "ext_meta": ext_meta,
        "raw_test": raw_test,
        "raw_train": raw_train,
        "train_meta": train_meta,
        "test_keys": k_test,
    }
    return (
        *loaders,
        scaler,
        sensor_coords,
        np.concatenate([y_train, y_val, y_test, y_ext], axis=0),
        downsample,
        metadata,
    )


class CrossPanelLayer(nn.Module):
    def __init__(self, dim, nhead=4, dropout=0.1):
        super().__init__()
        self.front_norm = nn.LayerNorm(dim)
        self.back_norm = nn.LayerNorm(dim)
        self.front_attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.back_attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.front_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.back_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, front, back):
        fq = self.front_norm(front)
        bq = self.back_norm(back)
        front_delta = self.front_attn(fq, bq, bq, need_weights=False)[0]
        back_delta = self.back_attn(bq, fq, fq, need_weights=False)[0]
        front = front + front_delta
        back = back + back_delta
        front = front + self.front_ffn(front)
        back = back + self.back_ffn(back)
        return front, back


class ReviewSourceQueryModel(nn.Module):
    def __init__(
        self,
        sensor_coords,
        feat_dim,
        coord_bounds,
        variant,
        time_scale,
        time_dropout,
    ):
        super().__init__()
        self.variant = variant
        self.use_time = variant != "no_time"
        self.use_cross = variant != "no_cross"
        self.use_queries = variant != "fixed_slots"
        self.coord_bounds = coord_bounds
        self.time_scale = time_scale
        self.time_dropout = time_dropout
        self.acoustic_features = [3, 4, 5, 6]
        self.register_buffer("sensor_coords", torch.tensor(sensor_coords, dtype=torch.float32))

        self.freq_panel_encoder = PlanarEncoder(in_channels=4, feat_dim=feat_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 24, feat_dim) * 0.02)
        self.cross_layers = nn.ModuleList([CrossPanelLayer(feat_dim) for _ in range(2)])

        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=21, stride=4, padding=10),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, feat_dim, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(feat_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.coord_encoder = nn.Sequential(
            nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU()
        )
        self.time_panel_encoder = PlanarEncoder(in_channels=feat_dim + 16, feat_dim=feat_dim)

        self.token_proj = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim * 2),
            nn.GELU(),
            nn.LayerNorm(feat_dim * 2),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim * 2,
            nhead=4,
            dim_feedforward=feat_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.memory_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        if self.use_queries:
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=feat_dim * 2,
                nhead=4,
                dim_feedforward=feat_dim * 4,
                dropout=0.1,
                batch_first=True,
                activation="gelu",
            )
            self.query_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
            self.source_queries = nn.Parameter(torch.randn(1, 2, feat_dim * 2) * 0.02)
            self.query_pos = nn.Parameter(torch.randn(1, 2, feat_dim * 2) * 0.02)
            self.coord_head = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim),
                nn.GELU(),
                nn.Linear(feat_dim, 3),
            )
            self.presence_head = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim // 2),
                nn.GELU(),
                nn.Linear(feat_dim // 2, 1),
            )
        else:
            self.fixed_coord_head = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim * 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(feat_dim * 2, 6),
            )
            self.fixed_presence_head = nn.Linear(feat_dim * 2, 2)

        self.num_sources_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def padded_bounds(self, device):
        min_x, max_x, min_y, max_y, min_z, max_z = self.coord_bounds
        mins = torch.tensor([min_x, min_y, min_z], dtype=torch.float32, device=device)
        maxs = torch.tensor([max_x, max_y, max_z], dtype=torch.float32, device=device)
        ranges = torch.clamp(maxs - mins, min=1e-4)
        return mins - 0.2 * ranges, maxs + 0.2 * ranges

    def norm_to_coord(self, coords_norm):
        mins, maxs = self.padded_bounds(coords_norm.device)
        return mins + coords_norm * (maxs - mins)

    def split_freq_panels(self, x):
        bsz = x.shape[0]
        y_sign = x[0, :, 1]
        front = x[:, y_sign > 0][:, :, self.acoustic_features]
        back = x[:, y_sign < 0][:, :, self.acoustic_features]
        front = front.permute(0, 2, 1).reshape(bsz, 4, 6, 4)
        back = back.permute(0, 2, 1).reshape(bsz, 4, 6, 4)
        return front, back

    def split_sensor_features(self, feat):
        bsz, _, channels = feat.shape
        y_sign = self.sensor_coords[:, 1]
        front = feat[:, y_sign > 0].permute(0, 2, 1).reshape(bsz, channels, 6, 4)
        back = feat[:, y_sign < 0].permute(0, 2, 1).reshape(bsz, channels, 6, 4)
        return front, back

    @staticmethod
    def panel_tokens(feat):
        return feat.flatten(2).permute(0, 2, 1)

    def frequency_tokens(self, x_freq):
        front, back = self.split_freq_panels(x_freq)
        front = self.panel_tokens(self.freq_panel_encoder(front)) + self.pos_embed
        back = self.panel_tokens(self.freq_panel_encoder(back)) + self.pos_embed
        if self.use_cross:
            for layer in self.cross_layers:
                front, back = layer(front, back)
        return torch.cat([front, back], dim=1)

    def time_tokens(self, x_time):
        bsz, n_sensors, n_time = x_time.shape
        temporal = self.temporal_encoder(
            x_time.reshape(bsz * n_sensors, 1, n_time)
        ).view(bsz, n_sensors, -1)
        coord_feat = self.coord_encoder(self.sensor_coords).unsqueeze(0).expand(bsz, -1, -1)
        front, back = self.split_sensor_features(torch.cat([temporal, coord_feat], dim=-1))
        front = self.panel_tokens(self.time_panel_encoder(front))
        back = self.panel_tokens(self.time_panel_encoder(back))
        tokens = torch.cat([front, back], dim=1)
        if self.training and self.time_dropout > 0:
            keep = (torch.rand(bsz, 1, 1, device=tokens.device) >= self.time_dropout).to(tokens.dtype)
            tokens = tokens * keep
        return tokens

    def forward(self, x_freq, x_time):
        freq = self.frequency_tokens(x_freq)
        if self.use_time:
            time = self.time_tokens(x_time)
        else:
            time = torch.zeros_like(freq)
        memory = self.token_proj(torch.cat([freq, self.time_scale * time], dim=-1))
        memory = self.memory_encoder(memory)
        global_feat = memory.mean(dim=1)

        if self.use_queries:
            queries = self.source_queries.expand(x_freq.size(0), -1, -1) + self.query_pos
            decoded = self.query_decoder(queries, memory)
            coords = self.norm_to_coord(torch.sigmoid(self.coord_head(decoded)))
            presence = self.presence_head(decoded).squeeze(-1)
        else:
            coords = self.norm_to_coord(
                torch.sigmoid(self.fixed_coord_head(global_feat).view(-1, 2, 3))
            )
            presence = self.fixed_presence_head(global_feat)
        count = self.num_sources_head(global_feat)
        return coords, presence, count


def set_loss(pred, target, n_src):
    total = pred.new_tensor(0.0)
    for i in range(pred.size(0)):
        if int(n_src[i].item()) == 1:
            d0 = ((pred[i, 0] - target[i, 0]) ** 2).sum()
            d1 = ((pred[i, 1] - target[i, 0]) ** 2).sum()
            total = total + torch.minimum(d0, d1)
        else:
            a = ((pred[i, 0] - target[i, 0]) ** 2).sum() + ((pred[i, 1] - target[i, 1]) ** 2).sum()
            b = ((pred[i, 0] - target[i, 1]) ** 2).sum() + ((pred[i, 1] - target[i, 0]) ** 2).sum()
            total = total + torch.minimum(a, b) / 2
    return total / pred.size(0)


def presence_target(pred, target, n_src):
    result = torch.zeros((pred.size(0), 2), dtype=torch.float32, device=pred.device)
    for i in range(pred.size(0)):
        if int(n_src[i].item()) == 1:
            d = torch.linalg.norm(pred[i] - target[i, 0].unsqueeze(0), dim=1)
            result[i, torch.argmin(d)] = 1.0
        else:
            result[i] = 1.0
    return result


def ordered_predictions(pred, target, n_src):
    ordered = pred.clone()
    for i in range(pred.size(0)):
        if int(n_src[i].item()) == 1:
            d = torch.linalg.norm(pred[i] - target[i, 0].unsqueeze(0), dim=1)
            if int(torch.argmin(d)) == 1:
                ordered[i] = pred[i, [1, 0]]
        else:
            a = torch.linalg.norm(pred[i, 0] - target[i, 0]) + torch.linalg.norm(pred[i, 1] - target[i, 1])
            b = torch.linalg.norm(pred[i, 0] - target[i, 1]) + torch.linalg.norm(pred[i, 1] - target[i, 0])
            if b < a:
                ordered[i] = pred[i, [1, 0]]
    return ordered


def run_batch(model, batch, device, presence_weight, count_weight):
    xf, xt, y, n_src = [item.to(device) for item in batch]
    if model.training and os.environ.get("REVIEW_DOMAIN_RANDOMIZATION", "0") != "1":
        gain = torch.exp(torch.randn(xf.size(0), 1, 1, device=device) * 0.08)
        xf = xf.clone()
        xt = xt.clone()
        xf[:, :, 3:6] = xf[:, :, 3:6] * gain
        xf[:, :, 3:6] = xf[:, :, 3:6] + torch.randn_like(xf[:, :, 3:6]) * 0.02
        xf[:, :, 6] = xf[:, :, 6] + torch.randn_like(xf[:, :, 6]) * 0.012
        xt = xt * gain + torch.randn_like(xt) * 0.012
    target = y.view(xf.size(0), 2, 3)
    pred, presence_logit, count_logit = model(xf, xt)
    coord = set_loss(pred, target, n_src)
    presence = F.binary_cross_entropy_with_logits(
        presence_logit, presence_target(pred.detach(), target, n_src)
    )
    count = F.binary_cross_entropy_with_logits(
        count_logit, (n_src - 1).unsqueeze(1)
    )
    loss = coord + presence_weight * presence + count_weight * count
    ordered = ordered_predictions(pred.detach(), target, n_src)
    err = compute_metrics(ordered, target, n_src)
    return loss, err


def train_epoch(model, loader, optimizer, device, presence_weight, count_weight):
    model.train()
    loss_sum = err_sum = 0.0
    count = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, err = run_batch(model, batch, device, presence_weight, count_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        n = batch[0].size(0)
        loss_sum += float(loss.item()) * n
        err_sum += float(err) * n
        count += n
    return loss_sum / count, err_sum / count


def evaluate(model, loader, device, presence_weight, count_weight):
    model.eval()
    loss_sum = err_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            loss, err = run_batch(model, batch, device, presence_weight, count_weight)
            n = batch[0].size(0)
            loss_sum += float(loss.item()) * n
            err_sum += float(err) * n
            count += n
    return loss_sum / count, err_sum / count


def save_predictions(model, loader, device, meta, output_csv):
    model.eval()
    rows = []
    cursor = 0
    with torch.no_grad():
        for xf, xt, y, n_src in loader:
            target = y.view(xf.size(0), 2, 3)
            pred, presence, count = model(xf.to(device), xt.to(device))
            pred = ordered_predictions(pred.cpu(), target, n_src).numpy()
            target = target.numpy()
            for i in range(xf.size(0)):
                row = meta.iloc[cursor].to_dict()
                cursor += 1
                ns = int(n_src[i].item())
                error1 = np.linalg.norm(pred[i, 0] - target[i, 0])
                if ns == 1:
                    error = error1
                    true2 = pred2 = [np.nan] * 3
                else:
                    error2 = np.linalg.norm(pred[i, 1] - target[i, 1])
                    error = (error1 + error2) / 2
                    true2 = target[i, 1]
                    pred2 = pred[i, 1]
                rows.append(
                    {
                        **row,
                        "N_sources": ns,
                        "True_X1": target[i, 0, 0],
                        "True_Y1": target[i, 0, 1],
                        "True_Z1": target[i, 0, 2],
                        "Pred_X1": pred[i, 0, 0],
                        "Pred_Y1": pred[i, 0, 1],
                        "Pred_Z1": pred[i, 0, 2],
                        "True_X2": true2[0],
                        "True_Y2": true2[1],
                        "True_Z2": true2[2],
                        "Pred_X2": pred2[0],
                        "Pred_Y2": pred2[1],
                        "Pred_Z2": pred2[2],
                        "Avg_Error_cm": float(error),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(output_csv, index=False)
    return result


def scene_counts(case_set):
    return {
        "scenes": len(case_set),
        "single_scenes": sum(key[0] == "S" for key in case_set),
        "dual_scenes": sum(key[0] == "D" for key in case_set),
        "frequency_rows": len(case_set) * 9,
    }


def main():
    variant = os.environ.get("REVIEW_VARIANT", "full").strip().lower()
    if variant not in {"full", "no_time", "no_cross", "fixed_slots"}:
        raise ValueError("REVIEW_VARIANT must be full, no_time, no_cross, or fixed_slots")
    seed = int(os.environ.get("REVIEW_SEED", "42"))
    cv_fold = int(os.environ.get("REVIEW_CV_FOLD", "-1"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "384"))
    feat_dim = int(os.environ.get("QUERY_FEAT_DIM", "48"))
    time_scale = float(os.environ.get("FUSION_TIME_SCALE", "0.03"))
    time_dropout = float(os.environ.get("FUSION_TIME_DROPOUT", "0.5"))
    presence_weight = float(os.environ.get("QUERY_PRESENCE_WEIGHT", "0.25"))
    count_weight = float(os.environ.get("QUERY_COUNT_WEIGHT", "0.35"))
    early_stop_patience = int(os.environ.get("REVIEW_EARLY_STOP_PATIENCE", "60"))
    early_stop_min_epochs = int(os.environ.get("REVIEW_EARLY_STOP_MIN_EPOCHS", "120"))
    run_name = os.environ.get(
        "REVIEW_RUN_NAME",
        f"{variant}_seed{seed}" if cv_fold < 0 else f"{variant}_fold{cv_fold}",
    )
    output_dir = OUTPUT_ROOT / run_name
    checkpoint_dir = CHECKPOINT_ROOT / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (
        train_loader,
        val_loader,
        test_loader,
        ext_loader,
        scaler,
        sensor_coords,
        all_y,
        downsample,
        metadata,
    ) = make_loaders(batch_size, seed, cv_fold)

    coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    bounds = (
        float(coords[:, 0].min()),
        float(coords[:, 0].max()),
        float(coords[:, 1].min()),
        float(coords[:, 1].max()),
        float(coords[:, 2].min()),
        float(coords[:, 2].max()),
    )
    model = ReviewSourceQueryModel(
        sensor_coords,
        feat_dim,
        bounds,
        variant,
        time_scale,
        time_dropout,
    ).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(os.environ.get("V2_LR", "3e-4")),
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6
    )
    best_path = checkpoint_dir / "best_model.pth"
    scaler_path = checkpoint_dir / "scaler.pkl"

    config = {
        "variant": variant,
        "seed": seed,
        "cv_fold": cv_fold,
        "epochs": epochs,
        "batch_size": batch_size,
        "feat_dim": feat_dim,
        "time_scale": time_scale,
        "time_dropout": time_dropout,
        "presence_weight": presence_weight,
        "count_weight": count_weight,
        "early_stop_patience": early_stop_patience,
        "early_stop_min_epochs": early_stop_min_epochs,
        "downsample": downsample,
        "coord_bounds": bounds,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train": scene_counts(metadata["train_cases"]),
        "validation": scene_counts(metadata["val_cases"]),
        "test": scene_counts(metadata["test_cases"]),
    }
    if os.environ.get("REVIEW_DOMAIN_RANDOMIZATION", "0") == "1":
        from training.domain_randomization import config_from_env

        config["domain_randomization"] = config_from_env().to_dict()
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)

    history = []
    best_val = float("inf")
    best_epoch = -1
    for epoch in range(1, epochs + 1):
        train_loss, train_err = train_epoch(
            model, train_loader, optimizer, device, presence_weight, count_weight
        )
        val_loss, val_err = evaluate(
            model, val_loader, device, presence_weight, count_weight
        )
        scheduler.step(epoch)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_err_cm": train_err,
                "val_loss": val_loss,
                "val_err_cm": val_err,
            }
        )
        if val_err < best_val:
            best_val = val_err
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "coord_bounds": bounds,
                    "sensor_coords": sensor_coords,
                    "config": config,
                    "test_cases": list(metadata["test_cases"]),
                },
                best_path,
            )
            joblib.dump(scaler, scaler_path)
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}/{epochs} | train {train_err:.3f} cm | "
                f"val {val_err:.3f} cm | best {best_val:.3f} cm",
                flush=True,
            )
        if (
            epoch >= early_stop_min_epochs
            and early_stop_patience > 0
            and epoch - best_epoch >= early_stop_patience
        ):
            print(
                f"Early stopping at epoch {epoch}; best epoch was {best_epoch}",
                flush=True,
            )
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_err = evaluate(
        model, test_loader, device, presence_weight, count_weight
    )
    pred = save_predictions(
        model, test_loader, device, metadata["test_meta"], output_dir / "test_predictions.csv"
    )
    ext_pred = save_predictions(
        model, ext_loader, device, metadata["ext_meta"], output_dir / "external_predictions.csv"
    )
    fused = save_frequency_fusion(
        output_dir / "test_predictions.csv", output_dir / "frequency_fused_predictions.csv"
    )
    ext_fused = save_frequency_fusion(
        output_dir / "external_predictions.csv",
        output_dir / "external_frequency_fused_predictions.csv",
    )

    summary = {
        **config,
        "best_epoch": best_epoch,
        "best_val_err_cm": best_val,
        "test_loss": test_loss,
        "test_loader_err_cm": test_err,
        "raw_mean_error_cm": float(pred["Avg_Error_cm"].mean()),
        "raw_median_error_cm": float(pred["Avg_Error_cm"].median()),
        "raw_p90_error_cm": float(pred["Avg_Error_cm"].quantile(0.90)),
        "raw_max_error_cm": float(pred["Avg_Error_cm"].max()),
        "fusion_mean_error_cm": float(fused["Avg_Fusion_Error_cm"].mean()),
        "fusion_median_error_cm": float(fused["Avg_Fusion_Error_cm"].median()),
        "fusion_p90_error_cm": float(fused["Avg_Fusion_Error_cm"].quantile(0.90)),
        "fusion_max_error_cm": float(fused["Avg_Fusion_Error_cm"].max()),
        "fusion_single_mean_cm": float(
            fused.loc[fused["N_sources"] == 1, "Avg_Fusion_Error_cm"].mean()
        ),
        "fusion_dual_mean_cm": float(
            fused.loc[fused["N_sources"] == 2, "Avg_Fusion_Error_cm"].mean()
        ),
        "external_fusion_mean_cm": float(ext_fused["Avg_Fusion_Error_cm"].mean()),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
    }
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_dir / "summary.csv", index=False)
    print("FINAL_SUMMARY", json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    main()
