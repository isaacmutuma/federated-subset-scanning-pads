"""
train_patchtst.py
-----------------
PatchTST training + subject-level evaluation for PADS IMU windows.
All paths and hyperparameters from config.py.

Key: evaluation aggregates per-window probabilities to subject level
(mean pooling), matching Varghese et al. 2024 evaluation protocol.

Run:
    python scripts/train_patchtst.py
"""

import sys, os, os.path as osp, json, warnings, zipfile
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.utils import resample
import pandas as pd

# ── Load config ───────────────────────────────────────────────────────────────
SCRIPT_DIR = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import config as C

sys.path.insert(0, C.REPO_DIR)
os.chdir(C.REPO_DIR)

from src.data.dataset import PADSDataset
from src.data.preprocessing import (bandpass_filter, segment_windows,
                                     compute_normalization_stats, apply_normalization)
from src.data.folds import generate_fold_splits
from src.training.metrics import (compute_metrics, aggregate_fold_metrics,
                                   print_fold_results, print_summary)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
print(f"Hyperparameters: d_model={C.D_MODEL}, heads={C.NUM_HEADS}, layers={C.NUM_LAYERS}, "
      f"ffn={C.FFN_DIM}, dropout={C.DROPOUT}, batch={C.BATCH_SIZE}, "
      f"lr={C.LR}, patience={C.PATIENCE}")

# ── Extract zip if needed ─────────────────────────────────────────────────────
if C.PADS_ZIP and not osp.exists(C.PADS_ROOT):
    print(f"Extracting {C.PADS_ZIP} ...")
    with zipfile.ZipFile(C.PADS_ZIP, 'r') as z:
        z.extractall(C.PADS_ROOT)
    print("Extraction complete.")

# ── Find dataset root ─────────────────────────────────────────────────────────
def find_pads_root(base):
    for root, dirs, files in os.walk(base):
        if 'movement' in dirs and 'patients' in dirs:
            return root
    return None

BASE_PATH = find_pads_root(C.PADS_ROOT)
assert BASE_PATH, f"PADS dataset not found under {C.PADS_ROOT}"
OBSERVATION_DIR = osp.join(BASE_PATH, 'movement')
PATIENTS_DIR    = osp.join(BASE_PATH, 'patients')
print(f"PADS root: {BASE_PATH}")

# ── Build manifest ────────────────────────────────────────────────────────────
def get_patient_label(patient_id):
    path = osp.join(PATIENTS_DIR, f'patient_{int(patient_id):03d}.json')
    with open(path) as f:
        return json.load(f).get('condition')

def build_manifest(n_patients=469):
    rows = []
    for pat_num in range(1, n_patients + 1):
        patient_id = f'{pat_num:03d}'
        label      = get_patient_label(pat_num)
        obs_path   = osp.join(OBSERVATION_DIR, f'observation_{patient_id}.json')
        with open(obs_path) as f:
            obs = json.load(f)
        for session in obs['session']:
            for record in session['records']:
                rows.append({'patient_id': patient_id, 'label': label,
                             'task':  session.get('record_name'),
                             'wrist': record.get('device_location'),
                             'filepath': record.get('file_name')})
    return pd.DataFrame(rows)

def load_timeseries(filepath):
    df = pd.read_csv(filepath, header=None)
    return df.iloc[:, 1:7].values.T.astype(np.float32)

print("Building manifest...")
manifest         = build_manifest()
all_labels_found = manifest['label'].unique().tolist()
HC_STR = next(l for l in all_labels_found if 'healthy'   in l.lower() or l == 'HC')
PD_STR = next(l for l in all_labels_found if 'parkinson' in l.lower() or l == 'PD')
LABEL_MAP = {HC_STR: 0, PD_STR: 1}
print(f'HC="{HC_STR}"  PD="{PD_STR}"')

filtered = manifest[manifest['label'].isin([HC_STR, PD_STR])].copy()
if C.TRAIN_WRIST is not None:
    filtered = filtered[filtered['wrist'] == C.TRAIN_WRIST]
print(f'Subjects: {filtered["patient_id"].nunique()}  Rows: {len(filtered)}')

# ── Window recordings ─────────────────────────────────────────────────────────
all_windows, all_labels_out, all_subject_ids = [], [], []
all_tasks, all_wrists = [], []
skipped = 0

print("Windowing recordings...")
for _, row in filtered.iterrows():
    fp = osp.join(BASE_PATH, 'movement', row['filepath'])
    if not osp.exists(fp): skipped += 1; continue
    try:    signal = load_timeseries(fp)
    except: skipped += 1; continue
    if signal.shape[1] < C.WINDOW_SIZE * C.N_WINDOWS: skipped += 1; continue
    sig_filt = bandpass_filter(signal, lowcut=C.LOWCUT, highcut=C.HIGHCUT, fs=C.FS)
    wins     = segment_windows(sig_filt, window_size=C.WINDOW_SIZE, step=C.WINDOW_SIZE)[:C.N_WINDOWS]
    if len(wins) < C.N_WINDOWS: skipped += 1; continue
    n = len(wins)
    all_windows.append(wins)
    all_labels_out.extend([LABEL_MAP[row['label']]] * n)
    all_subject_ids.extend([int(row['patient_id'])] * n)
    all_tasks.extend([row['task']] * n)
    all_wrists.extend([row['wrist']] * n)

windows     = np.concatenate(all_windows, axis=0)
labels      = np.array(all_labels_out,  dtype=np.int64)
subject_ids = np.array(all_subject_ids, dtype=np.int64)
tasks       = np.array(all_tasks)
wrists      = np.array(all_wrists)

relaxed_rw_mask = (tasks == 'Relaxed') & (wrists == 'RightWrist')
print(f"Windows: {windows.shape}  HC={(labels==0).sum()}  PD={(labels==1).sum()}")
print(f"Relaxed+RW: {relaxed_rw_mask.sum()}")
print(f"Skipped: {skipped}")

unique_subjects = np.unique(subject_ids)
subject_labels  = np.array([labels[subject_ids == s][0] for s in unique_subjects])
folds = generate_fold_splits(unique_subjects, subject_labels,
                              n_splits=C.N_SPLITS, random_state=C.RANDOM_STATE,
                              val_fraction=0.2,
                              save_path=osp.join(C.OUTPUT_DIR, 'fold_splits.pkl'))

np.save(osp.join(C.OUTPUT_DIR, 'windows.npy'),         windows)
np.save(osp.join(C.OUTPUT_DIR, 'labels.npy'),          labels)
np.save(osp.join(C.OUTPUT_DIR, 'subject_ids.npy'),     subject_ids)
np.save(osp.join(C.OUTPUT_DIR, 'relaxed_rw_mask.npy'), relaxed_rw_mask.astype(np.bool_))
print("Data saved.")

# ── Model ─────────────────────────────────────────────────────────────────────
from transformers import PatchTSTConfig, PatchTSTModel

class PatchTSTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        config = PatchTSTConfig(
            num_input_channels=6,
            context_length=C.WINDOW_SIZE,
            patch_length=C.PATCH_LEN,
            stride=C.STRIDE,
            d_model=C.D_MODEL,
            num_attention_heads=C.NUM_HEADS,
            num_hidden_layers=C.NUM_LAYERS,
            ffn_dim=C.FFN_DIM,
            dropout=C.DROPOUT,
            head_dropout=C.DROPOUT,
            pooling_type='mean',
            channel_attention=False,
            scaling='std',
            loss='mse',
            num_targets=1,
        )
        self.encoder    = PatchTSTModel(config)
        encoder_dim     = C.D_MODEL * 6
        self.classifier = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Dropout(C.DROPOUT),
            nn.Linear(encoder_dim, 64),
            nn.GELU(),
            nn.Dropout(C.DROPOUT),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        out    = self.encoder(past_values=x.permute(0, 2, 1))
        pooled = out.last_hidden_state.mean(dim=2)
        return self.classifier(pooled.reshape(pooled.size(0), -1))

    def get_activations(self, x):
        out    = self.encoder(past_values=x.permute(0, 2, 1))
        pooled = out.last_hidden_state.mean(dim=2)
        return pooled.reshape(pooled.size(0), -1).detach()

# Sanity check
_m = PatchTSTClassifier().to(device)
_x = torch.randn(4, 6, C.WINDOW_SIZE).to(device)
print(f"Model output: {_m(_x).shape}  Params: {sum(p.numel() for p in _m.parameters()):,}")
del _m, _x

# ── Training ──────────────────────────────────────────────────────────────────
RESULTS_FILE = osp.join(C.RESULTS_DIR, 'patchtst_results.json')
fold_metrics = []

for fold_idx, fold in enumerate(folds):
    ckpt_path = osp.join(C.CKPT_DIR, f'patchtst_fold{fold_idx+1}_best.pt')

    print(f"\n{'='*55}\nFOLD {fold_idx+1}/{C.N_SPLITS}\n{'='*55}")

    train_mask = np.isin(subject_ids, fold['train_subjects'])
    val_mask   = np.isin(subject_ids, fold['val_subjects'])
    test_mask  = np.isin(subject_ids, fold['test_subjects'])

    train_win, train_lab = windows[train_mask], labels[train_mask]
    val_win,   val_lab   = windows[val_mask],   labels[val_mask]
    test_win,  test_lab  = windows[test_mask],  labels[test_mask]
    test_subj            = subject_ids[test_mask]

    mean, std = compute_normalization_stats(train_win)
    train_win = apply_normalization(train_win, mean, std)
    val_win   = apply_normalization(val_win,   mean, std)
    test_win  = apply_normalization(test_win,  mean, std)

    # Oversample HC to balance training
    hc_idx = np.where(train_lab == 0)[0]
    pd_idx = np.where(train_lab == 1)[0]
    hc_os  = resample(hc_idx, replace=True, n_samples=len(pd_idx), random_state=C.RANDOM_STATE + fold_idx)
    idx    = np.concatenate([hc_os, pd_idx])
    np.random.RandomState(C.RANDOM_STATE + fold_idx).shuffle(idx)
    train_win, train_lab = train_win[idx], train_lab[idx]

    torch.manual_seed(C.RANDOM_STATE + fold_idx)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(C.RANDOM_STATE + fold_idx)
    gen = torch.Generator().manual_seed(C.RANDOM_STATE + fold_idx)

    train_loader = DataLoader(PADSDataset(train_win, train_lab),
                              batch_size=C.BATCH_SIZE, shuffle=True, drop_last=True, generator=gen)
    val_loader   = DataLoader(PADSDataset(val_win,   val_lab),
                              batch_size=C.BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(PADSDataset(test_win,  test_lab),
                              batch_size=C.BATCH_SIZE, shuffle=False)

    # ── Skip fold if checkpoint exists ────────────────────────────────────────
    if osp.exists(ckpt_path):
        print(f"Checkpoint found — skipping training for fold {fold_idx+1}")
        model = PatchTSTClassifier().to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()
    else:
        # ── Train from scratch ────────────────────────────────────────────────
        print(f"Train: {train_win.shape[0]:,}  HC={(train_lab==0).sum():,}  PD={(train_lab==1).sum():,}")
        print(f"Val:   {val_win.shape[0]:,}    Test: {test_win.shape[0]:,}")

        model     = PatchTSTClassifier().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=C.MAX_EPOCHS)
        criterion = nn.CrossEntropyLoss()

        best_val_loss    = float('inf')
        patience_counter = 0

        for epoch in range(1, C.MAX_EPOCHS + 1):
            model.train()
            train_loss, n_seen = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(x)
                n_seen += len(x)
            train_loss /= max(1, n_seen)
            scheduler.step()

            model.eval()
            val_loss, n_val = 0.0, 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    val_loss += criterion(model(x), y).item() * len(x)
                    n_val += len(x)
            val_loss /= max(1, n_val)
            print(f"Epoch {epoch:3d}/{C.MAX_EPOCHS}  Train: {train_loss:.4f}  Val: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss    = val_loss
                patience_counter = 0
                tmp_ckpt = f'{ckpt_path}.tmp'
                torch.save(model.state_dict(), tmp_ckpt)
                os.replace(tmp_ckpt, ckpt_path)
            else:
                patience_counter += 1
                if patience_counter >= C.PATIENCE:
                    print(f"Early stopping at epoch {epoch}  (best val: {best_val_loss:.4f})")
                    break

        if not np.isfinite(best_val_loss):
            raise RuntimeError(f"Fold {fold_idx + 1} failed: best_val_loss={best_val_loss}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()

    # ── Evaluate: subject-level mean pooling ──────────────────────────────────
    all_probs, all_true, all_subj_ids = [], [], []
    with torch.no_grad():
        offset = 0
        for x, y in test_loader:
            probs = torch.softmax(model(x.to(device)), dim=1)[:, 1]
            all_probs.append(probs.cpu().numpy())
            all_true.append(y.numpy())
            all_subj_ids.append(test_subj[offset:offset + len(x)])
            offset += len(x)

    all_probs    = np.concatenate(all_probs)
    all_true     = np.concatenate(all_true)
    all_subj_ids = np.concatenate(all_subj_ids)

    # Aggregate per subject — mean pool window probabilities
    unique_test_subj = np.unique(all_subj_ids)
    subj_probs = np.array([all_probs[all_subj_ids == s].mean() for s in unique_test_subj])
    subj_true  = np.array([all_true [all_subj_ids == s][0]     for s in unique_test_subj])

    print(f"Subject-level: {len(unique_test_subj)} subjects  "
          f"HC={(subj_true==0).sum()}  PD={(subj_true==1).sum()}")

    metrics = compute_metrics(subj_true, subj_probs)
    fold_metrics.append(metrics)
    print_fold_results(fold_idx, metrics)

    with open(RESULTS_FILE, 'w') as f:
        json.dump({'fold_metrics': fold_metrics,
                   'folds_complete': fold_idx + 1,
                   'evaluation': 'subject-level mean pooling'}, f, indent=2)

# ── Summary ───────────────────────────────────────────────────────────────────
agg = aggregate_fold_metrics(fold_metrics)
print_summary(agg)

with open(RESULTS_FILE, 'w') as f:
    json.dump({'fold_metrics': fold_metrics, 'aggregate': agg,
               'evaluation': 'subject-level mean pooling'}, f, indent=2)

print(f"\nResults:     {RESULTS_FILE}")
print(f"Checkpoints: {C.CKPT_DIR}")
print("DONE.")
