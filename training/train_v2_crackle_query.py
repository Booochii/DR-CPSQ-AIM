import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from network.model_v2 import PlanarEncoder
from training.train_v2 import compute_metrics
from training.train_v2_crackle import save_frequency_fusion
from training.train_v2_crackle_freq_time_fusion import make_loaders


OUTPUT_DIR = Path(os.environ.get("QUERY_OUTPUT_DIR", "outputs_v2/crackle_query"))
CHECKPOINT_DIR = Path(os.environ.get("QUERY_CHECKPOINT_DIR", "checkpoints/crackle_query"))


class FrequencyTimeSourceQueryModel(nn.Module):
    def __init__(
        self,
        sensor_coords,
        feat_dim=64,
        coord_bounds=None,
        time_scale=0.03,
        time_dropout=0.5,
        residual_l2_weight=0.02,
    ):
        super().__init__()
        self.coord_bounds = coord_bounds
        self.time_scale = time_scale
        self.time_dropout = time_dropout
        self.residual_l2_weight = residual_l2_weight
        self.last_residual_penalty = None
        self.acoustic_features = [3, 4, 5, 6]
        self.register_buffer("sensor_coords", torch.tensor(sensor_coords, dtype=torch.float32))

        self.freq_panel_encoder = PlanarEncoder(in_channels=4, feat_dim=feat_dim)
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
        self.coord_encoder = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU())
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
        self.num_sources_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def padded_bounds(self, device=None):
        if self.coord_bounds is None:
            mins = torch.zeros(3, dtype=torch.float32, device=device)
            maxs = torch.ones(3, dtype=torch.float32, device=device)
        else:
            min_x, max_x, min_y, max_y, min_z, max_z = self.coord_bounds
            mins = torch.tensor([min_x, min_y, min_z], dtype=torch.float32, device=device)
            maxs = torch.tensor([max_x, max_y, max_z], dtype=torch.float32, device=device)
        ranges = torch.clamp(maxs - mins, min=1e-4)
        return mins - 0.2 * ranges, maxs + 0.2 * ranges

    def norm_to_coord(self, coords_norm):
        mins, maxs = self.padded_bounds(coords_norm.device)
        return mins + coords_norm * (maxs - mins)

    def _split_freq_panels(self, x):
        bsz = x.shape[0]
        y_sign = x[0, :, 1]
        front_mask = y_sign > 0
        back_mask = y_sign < 0
        front = x[:, front_mask][:, :, self.acoustic_features].permute(0, 2, 1).reshape(bsz, 4, 6, 4)
        back = x[:, back_mask][:, :, self.acoustic_features].permute(0, 2, 1).reshape(bsz, 4, 6, 4)
        return front, back

    def _split_sensor_features(self, feat):
        bsz, _, channels = feat.shape
        y_sign = self.sensor_coords[:, 1]
        front_mask = y_sign > 0
        back_mask = y_sign < 0
        front = feat[:, front_mask].permute(0, 2, 1).reshape(bsz, channels, 6, 4)
        back = feat[:, back_mask].permute(0, 2, 1).reshape(bsz, channels, 6, 4)
        return front, back

    def _tokens_from_panel_features(self, front_feat, back_feat):
        front = front_feat.flatten(2).permute(0, 2, 1)
        back = back_feat.flatten(2).permute(0, 2, 1)
        return torch.cat([front, back], dim=1)

    def forward(self, x_freq, x_time):
        bsz, n_sensors, n_time = x_time.shape
        f_front, f_back = self._split_freq_panels(x_freq)
        f_front_feat = self.freq_panel_encoder(f_front)
        f_back_feat = self.freq_panel_encoder(f_back)
        f_tokens = self._tokens_from_panel_features(f_front_feat, f_back_feat)

        temporal = self.temporal_encoder(x_time.reshape(bsz * n_sensors, 1, n_time)).view(bsz, n_sensors, -1)
        coord_feat = self.coord_encoder(self.sensor_coords).unsqueeze(0).expand(bsz, -1, -1)
        t_front, t_back = self._split_sensor_features(torch.cat([temporal, coord_feat], dim=-1))
        t_front_feat = self.time_panel_encoder(t_front)
        t_back_feat = self.time_panel_encoder(t_back)
        t_tokens = self._tokens_from_panel_features(t_front_feat, t_back_feat)

        if self.training and self.time_dropout > 0:
            keep = (torch.rand(bsz, 1, 1, device=t_tokens.device) >= self.time_dropout).to(t_tokens.dtype)
            t_tokens = t_tokens * keep
        self.last_residual_penalty = t_tokens.pow(2).mean()

        memory = self.token_proj(torch.cat([f_tokens, self.time_scale * t_tokens], dim=-1))
        memory = self.memory_encoder(memory)
        global_feat = memory.mean(dim=1)

        queries = self.source_queries.expand(bsz, -1, -1) + self.query_pos
        decoded = self.query_decoder(queries, memory)
        coords_norm = torch.sigmoid(self.coord_head(decoded))
        coords = self.norm_to_coord(coords_norm)
        presence_logit = self.presence_head(decoded).squeeze(-1)
        n_src_logit = self.num_sources_head(global_feat)
        return coords, presence_logit, n_src_logit


def query_set_loss(pred, target, n_src):
    bsz = pred.shape[0]
    total = pred.new_tensor(0.0)
    for i in range(bsz):
        n = int(n_src[i].item())
        if n == 1:
            d0 = ((pred[i, 0] - target[i, 0]) ** 2).sum()
            d1 = ((pred[i, 1] - target[i, 0]) ** 2).sum()
            total = total + torch.min(d0, d1)
        else:
            loss_a = ((pred[i, 0] - target[i, 0]) ** 2).sum() + ((pred[i, 1] - target[i, 1]) ** 2).sum()
            loss_b = ((pred[i, 0] - target[i, 1]) ** 2).sum() + ((pred[i, 1] - target[i, 0]) ** 2).sum()
            total = total + torch.min(loss_a, loss_b) / 2
    return total / bsz


def presence_targets_and_order(pred, target, n_src):
    bsz = pred.shape[0]
    presence = torch.zeros((bsz, 2), device=pred.device, dtype=torch.float32)
    ordered_pred = pred.clone()
    for i in range(bsz):
        n = int(n_src[i].item())
        if n == 1:
            d0 = torch.linalg.norm(pred[i, 0] - target[i, 0])
            d1 = torch.linalg.norm(pred[i, 1] - target[i, 0])
            presence[i, 0 if d0 <= d1 else 1] = 1.0
        else:
            err_a = torch.linalg.norm(pred[i, 0] - target[i, 0]) + torch.linalg.norm(pred[i, 1] - target[i, 1])
            err_b = torch.linalg.norm(pred[i, 0] - target[i, 1]) + torch.linalg.norm(pred[i, 1] - target[i, 0])
            presence[i, :] = 1.0
            if err_b < err_a:
                ordered_pred[i] = pred[i, [1, 0]]
    return presence, ordered_pred


def run_batch(model, xf, xt, y, n_src, device):
    xf, xt, y, n_src = xf.to(device), xt.to(device), y.to(device), n_src.to(device)
    target = y.view(xf.size(0), 2, 3)
    pred, presence_logit, n_logit = model(xf, xt)
    coord_loss = query_set_loss(pred, target, n_src)
    presence_target, _ = presence_targets_and_order(pred.detach(), target, n_src)
    presence_loss = F.binary_cross_entropy_with_logits(presence_logit, presence_target)
    cls_loss = F.binary_cross_entropy_with_logits(n_logit, (n_src - 1).unsqueeze(1))
    presence_weight = float(os.environ.get("QUERY_PRESENCE_WEIGHT", "0.25"))
    count_weight = float(os.environ.get("QUERY_COUNT_WEIGHT", "0.35"))
    loss = coord_loss + presence_weight * presence_loss + count_weight * cls_loss
    if getattr(model, "residual_l2_weight", 0.0) > 0 and model.last_residual_penalty is not None:
        loss = loss + model.residual_l2_weight * model.last_residual_penalty
    _, ordered_pred = presence_targets_and_order(pred.detach(), target, n_src)
    err = compute_metrics(ordered_pred, target, n_src)
    return loss, err


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    for xf, xt, y, n_src in loader:
        optimizer.zero_grad()
        loss, err = run_batch(model, xf, xt, y, n_src, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.item()) * xf.size(0)
        total_err += float(err) * xf.size(0)
        total_n += xf.size(0)
    return total_loss / total_n, total_err / total_n


def evaluate(model, loader, device):
    model.eval()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    with torch.no_grad():
        for xf, xt, y, n_src in loader:
            loss, err = run_batch(model, xf, xt, y, n_src, device)
            total_loss += float(loss.item()) * xf.size(0)
            total_err += float(err) * xf.size(0)
            total_n += xf.size(0)
    return total_loss / total_n, total_err / total_n


def save_predictions(model, loader, device, meta, output_csv):
    model.eval()
    rows, cursor = [], 0
    with torch.no_grad():
        for xf, xt, y, n_src in loader:
            xf, xt = xf.to(device), xt.to(device)
            target = y.view(xf.size(0), 2, 3).numpy()
            pred, presence_logit, n_logit = model(xf, xt)
            pred = pred.cpu().numpy()
            presence_prob = torch.sigmoid(presence_logit).cpu().numpy()
            prob_two = torch.sigmoid(n_logit).cpu().numpy().reshape(-1)
            ns = n_src.numpy().astype(int)
            for i in range(xf.size(0)):
                row = meta.iloc[cursor].to_dict()
                cursor += 1
                true1, true2 = target[i, 0], target[i, 1]
                pred1, pred2 = pred[i, 0], pred[i, 1]
                if ns[i] == 1:
                    if np.linalg.norm(pred2 - true1) < np.linalg.norm(pred1 - true1):
                        pred1, pred2 = pred2, pred1
                    avg_err = float(np.linalg.norm(pred1 - true1))
                    true2 = pred2 = np.array([np.nan, np.nan, np.nan])
                else:
                    err_a = np.linalg.norm(pred1 - true1) + np.linalg.norm(pred2 - true2)
                    err_b = np.linalg.norm(pred1 - true2) + np.linalg.norm(pred2 - true1)
                    if err_b < err_a:
                        pred1, pred2 = pred2, pred1
                        avg_err = float(err_b / 2)
                    else:
                        avg_err = float(err_a / 2)
                rows.append(
                    {
                        **row,
                        "N_sources": ns[i],
                        "Pred_N2_Prob": float(prob_two[i]),
                        "Presence_Q1": float(presence_prob[i, 0]),
                        "Presence_Q2": float(presence_prob[i, 1]),
                        "True_X1": true1[0],
                        "True_Y1": true1[1],
                        "True_Z1": true1[2],
                        "Pred_X1": pred1[0],
                        "Pred_Y1": pred1[1],
                        "Pred_Z1": pred1[2],
                        "True_X2": true2[0],
                        "True_Y2": true2[1],
                        "True_Z2": true2[2],
                        "Pred_X2": pred2[0],
                        "Pred_Y2": pred2[1],
                        "Pred_Z2": pred2[2],
                        "Avg_Error_cm": avg_err,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    return out


def summarize_by_sources(fused_df):
    rows = {}
    for n_src, group in fused_df.groupby("N_sources"):
        rows[f"fusion_mean_n{int(n_src)}_cm"] = float(group["Avg_Fusion_Error_cm"].mean())
        rows[f"fusion_median_n{int(n_src)}_cm"] = float(group["Avg_Fusion_Error_cm"].median())
        rows[f"fusion_p90_n{int(n_src)}_cm"] = float(group["Avg_Fusion_Error_cm"].quantile(0.90))
        rows[f"fusion_max_n{int(n_src)}_cm"] = float(group["Avg_Fusion_Error_cm"].max())
    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "384"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
    train_loader, val_loader, test_loader, ext_loader, scaler, test_meta, ext_meta, sensor_coords, all_y, downsample = make_loaders(batch_size)
    coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    bounds = (
        float(coords[:, 0].min()),
        float(coords[:, 0].max()),
        float(coords[:, 1].min()),
        float(coords[:, 1].max()),
        float(coords[:, 2].min()),
        float(coords[:, 2].max()),
    )
    print(f"Device: {device}")
    print(f"Downsample: {downsample}")
    print(f"Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}, external={len(ext_loader.dataset)}")
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})")
    model = FrequencyTimeSourceQueryModel(
        sensor_coords=sensor_coords,
        feat_dim=int(os.environ.get("QUERY_FEAT_DIM", "64")),
        coord_bounds=bounds,
        time_scale=float(os.environ.get("FUSION_TIME_SCALE", "0.03")),
        time_dropout=float(os.environ.get("FUSION_TIME_DROPOUT", "0.5")),
        residual_l2_weight=float(os.environ.get("FUSION_RESIDUAL_L2", "0.02")),
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=float(os.environ.get("V2_LR", "3e-4")), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)
    best_path = CHECKPOINT_DIR / "best_v2_crackle_query_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_crackle_query.pkl"
    history, best_val = [], float("inf")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_err = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = evaluate(model, val_loader, device)
        scheduler.step(epoch)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_err_cm": tr_err, "val_loss": val_loss, "val_err_cm": val_err})
        if val_err < best_val:
            best_val = val_err
            torch.save({"model_state_dict": model.state_dict(), "coord_bounds": bounds, "sensor_coords": sensor_coords}, best_path)
            joblib.dump({"scaler": scaler, "preprocess": "freq_per_sample_plus_time_mad_query_v1"}, scaler_path)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{epochs} | train err {tr_err:.3f} cm | val err {val_err:.3f} cm | val loss {val_loss:.4f}")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_err = evaluate(model, test_loader, device)
    ext_loss, ext_err = evaluate(model, ext_loader, device)
    pred_df = save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")
    ext_df = save_predictions(model, ext_loader, device, ext_meta, OUTPUT_DIR / "external_single_test_predictions.csv")
    fused_df = save_frequency_fusion(OUTPUT_DIR / "test_predictions.csv", OUTPUT_DIR / "frequency_fused_predictions.csv")
    ext_fused_df = save_frequency_fusion(
        OUTPUT_DIR / "external_single_test_predictions.csv",
        OUTPUT_DIR / "external_single_frequency_fused_predictions.csv",
    )
    summary = {
        "best_val_err_cm": best_val,
        "test_loss": test_loss,
        "test_err_cm": test_err,
        "test_mean_error_cm": float(pred_df["Avg_Error_cm"].mean()),
        "test_median_error_cm": float(pred_df["Avg_Error_cm"].median()),
        "test_p90_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.90)),
        "test_max_error_cm": float(pred_df["Avg_Error_cm"].max()),
        "fusion_mean_error_cm": float(fused_df["Avg_Fusion_Error_cm"].mean()),
        "fusion_median_error_cm": float(fused_df["Avg_Fusion_Error_cm"].median()),
        "fusion_p90_error_cm": float(fused_df["Avg_Fusion_Error_cm"].quantile(0.90)),
        "fusion_max_error_cm": float(fused_df["Avg_Fusion_Error_cm"].max()),
        **summarize_by_sources(fused_df),
        "external_single_loss": ext_loss,
        "external_single_err_cm": ext_err,
        "external_single_fusion_mean_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].mean()),
        "external_single_fusion_median_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].median()),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
        "prediction_csv": str(OUTPUT_DIR / "test_predictions.csv"),
        "frequency_fusion_csv": str(OUTPUT_DIR / "frequency_fused_predictions.csv"),
        "external_prediction_csv": str(OUTPUT_DIR / "external_single_test_predictions.csv"),
        "external_frequency_fusion_csv": str(OUTPUT_DIR / "external_single_frequency_fused_predictions.csv"),
    }
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "summary.csv", index=False)
    print("Final summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
