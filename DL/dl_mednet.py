"""
dl_mednet.py — Transfer learning MedNet / MedicalNet (ResNet-18 3D pré-entraîné)
================================================================================
Reprend l'idée du `DL_MEDNET.py` du collègue (suggestion de l'encadrant) mais :
  - télécharge un checkpoint MedicalNet explicitement versionné, vérifie son
    SHA-256 et le charge dans l'architecture ResNet-18 3D de MONAI ;
  - applique le PROTOCOLE CORRIGÉ : grille dense, one-hot aligné, split val
    interne (pas de fuite vers le test), best-weight restore, early stopping.

ResNet-18 3D pré-entraîné sur 23 datasets médicaux (Med3D / Tencent MedicalNet),
encodeur 512-d, fine-tuné sur nos volumes de dose ; tête MLP + features cliniques.

Usage : python -u DL/dl_mednet.py --data mask --features clinical --epochs 30
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

from monai.networks.nets import resnet18
import dl_cardiac as dl

TARGET = dl.TARGET
SEED = dl.RANDOM_STATE

MEDICALNET_REPO_ID = "TencentMedicalNet/MedicalNet-Resnet18"
MEDICALNET_FILENAME = "resnet_18_23dataset.pth"
MEDICALNET_REVISION = "758fe285bc8ab565eb4f9f965810f1d1a3f79491"
MEDICALNET_SHA256 = "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_weights(spec):
    """Resolve a pinned MedicalNet checkpoint, an explicit file, or no weights."""
    if spec == "none":
        return None, {
            "mode": "random-initialization",
            "source": None,
            "sha256": None,
        }

    if spec == "medicalnet":
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "MedicalNet download needs huggingface-hub; install requirements.txt "
                "or pass --weights /path/to/checkpoint.pth."
            ) from exc
        checkpoint = Path(hf_hub_download(
            repo_id=MEDICALNET_REPO_ID,
            filename=MEDICALNET_FILENAME,
            revision=MEDICALNET_REVISION,
        ))
        expected_sha256 = MEDICALNET_SHA256
        source = (
            f"https://huggingface.co/{MEDICALNET_REPO_ID}/resolve/"
            f"{MEDICALNET_REVISION}/{MEDICALNET_FILENAME}"
        )
        mode = "medicalnet-23-dataset"
    else:
        checkpoint = Path(spec).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        expected_sha256 = None
        source = str(checkpoint)
        mode = "explicit-checkpoint"

    actual_sha256 = sha256_file(checkpoint)
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"MedicalNet checksum mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}."
        )
    return checkpoint, {
        "mode": mode,
        "source": source,
        "repository": MEDICALNET_REPO_ID if spec == "medicalnet" else None,
        "revision": MEDICALNET_REVISION if spec == "medicalnet" else None,
        "filename": checkpoint.name,
        "sha256": actual_sha256,
    }


class MedNet(nn.Module):
    """ResNet-18 3D MedicalNet pré-entraîné (encodeur gelé/fine-tuné) + tête clinique."""
    def __init__(self, n_clinical, dropout=0.4, freeze_until="layer1",
                 checkpoint_path=None):
        super().__init__()
        self.encoder = resnet18(
            pretrained=False, spatial_dims=3, n_input_channels=1,
            feed_forward=False, shortcut_type="A", bias_downsample=True,
        )  # forward(x) -> (B, 512)
        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            state = checkpoint.get("state_dict", checkpoint)
            state = {key.removeprefix("module."): value for key, value in state.items()}
            self.encoder.load_state_dict(state, strict=True)
        # gel des blocs bas-niveau (génériques) pour limiter le surapprentissage
        self._frozen = []
        if freeze_until:
            order = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]
            stop = order.index(freeze_until)
            names = order[: stop + 1]
            for n, m in self.encoder.named_children():
                if n in names:
                    self._frozen.append(m)
                    for p in m.parameters():
                        p.requires_grad = False
        self.head = nn.Sequential(
            nn.Linear(512 + n_clinical, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def freeze_eval(self):
        """Garde les blocs gelés en mode eval (BatchNorm : stats figées)."""
        for m in self._frozen:
            m.eval()

    def forward(self, voxels, clinical):
        f = self.encoder(voxels)
        if clinical.shape[1] > 0:
            f = torch.cat([f, clinical], dim=1)
        return self.head(f).squeeze(1)

    @torch.no_grad()
    def embed(self, voxels):
        return self.encoder(voxels)


def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def make_loader(grids, rows, X, df, dose_scale, shuffle, batch):
    sub = df.iloc[rows]
    ds = dl.CardiacDataset(grids[sub["grid_pos"].to_numpy()], X,
                           sub[TARGET].to_numpy(), dose_scale, flatten_mask=None)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


def train_fold(model, train_loader, val_loader, criterion, device, epochs, lr, patience):
    """Comme dl.train_one_fold mais garde les blocs gelés en eval (BN figé)."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=4, factor=0.5)
    best, best_state, bad = float("inf"), None, 0
    hist = {"train": [], "val": []}

    def epoch(loader, train):
        model.train(train); model.freeze_eval()
        tot, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for b in loader:
                v = b["voxels"].to(device); c = b["clinical"].to(device); y = b["event"].to(device)
                if train: opt.zero_grad()
                loss = criterion(model(v, c), y)
                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                tot += loss.item() * len(y); n += len(y)
        return tot / max(n, 1)

    for ep in range(epochs):
        tr = epoch(train_loader, True); vl = epoch(val_loader, False)
        sched.step(vl); hist["train"].append(tr); hist["val"].append(vl)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    if best_state: model.load_state_dict(best_state)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(dl.FEATURE_SETS), default="clinical")
    ap.add_argument("--data", choices=list(dl.DATA_VARIANTS), default="mask")
    ap.add_argument("--cv", choices=["stratified", "group"], default="stratified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--freeze_until", default="layer2", help="conv1|bn1|layer1|layer2|layer3|layer4|'' (rien)")
    ap.add_argument(
        "--weights",
        default="medicalnet",
        help="medicalnet (pinned download), none, or an explicit checkpoint path",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"device={device} | features={args.features} | freeze_until={args.freeze_until}")

    df, grids = dl.build_dataset(args.data, args.limit)
    y = df[TARGET].to_numpy()
    feats = dl.FEATURE_SETS[args.features]
    checkpoint_path, weights_metadata = resolve_weights(args.weights)
    print(f"weights={weights_metadata['mode']} | sha256={weights_metadata['sha256']}")

    splits = dl.make_outer_splits(df, y, args.cv, args.folds)
    oof = np.full(len(df), np.nan); aucs = []; hists = []
    fold_metadata = []

    for f, (tr, te) in enumerate(splits):
        fit, val = dl.make_internal_validation_split(
            tr,
            y,
            groups=df["ctr"].to_numpy() if args.cv == "group" else None,
            val_fraction=args.val_fraction,
            random_state=SEED + f,
        )
        dose_scale, _ = dl.fit_voxel_preprocessing(
            grids,
            df.iloc[fit]["grid_pos"].to_numpy(),
            use_active_mask=False,
        )

        prep = dl.ClinicalPrep(feats)
        Xf = prep.fit_transform(df.iloc[fit]); Xv = prep.transform(df.iloc[val]); Xt = prep.transform(df.iloc[te])
        nclin = Xf.shape[1]

        tl = make_loader(grids, fit, Xf, df, dose_scale, True, args.batch)
        vl = make_loader(grids, val, Xv, df, dose_scale, False, args.batch)
        el = make_loader(grids, te,  Xt, df, dose_scale, False, args.batch)

        model = MedNet(
            nclin,
            dropout=0.4,
            freeze_until=(args.freeze_until or None),
            checkpoint_path=checkpoint_path,
        ).to(device)
        npar = sum(p.numel() for p in model.parameters() if p.requires_grad)
        npos = int(df.iloc[fit][TARGET].sum()); nneg = len(fit) - npos
        pw = torch.tensor([nneg / max(npos, 1)], dtype=torch.float32, device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)

        h = train_fold(model, tl, vl, crit, device, args.epochs, args.lr, args.patience)
        hists.append(h)
        p, e = dl.predict(model, el, device)
        auc = roc_auc_score(e, p); aucs.append(auc); oof[te] = p
        print(f"  Fold {f+1}/{args.folds} | trainable={npar:,} | epochs={len(h['train'])} | "
              f"AUC={auc:.4f} | dose_scale={dose_scale:.3f} | "
              f"test ctr={df.iloc[te]['ctr'].value_counts().to_dict()}", flush=True)
        fold_metadata.append({
            "fold": f + 1,
            "fit_size": int(len(fit)),
            "validation_size": int(len(val)),
            "test_size": int(len(te)),
            "dose_scale_p99": dose_scale,
            "roc_auc": float(auc),
        })

    aucs = np.array(aucs)
    print(f"\n  MedNet ({args.features}) AUC-ROC : {aucs.mean():.4f} ± {aucs.std():.4f}  "
          f"(folds: {', '.join(f'{a:.3f}' for a in aucs)})")
    valid = ~np.isnan(oof)
    for thr in (0.5, float(y.mean())):
        tn, fp, fn, tp = confusion_matrix(y[valid], (oof[valid] >= thr).astype(int)).ravel()
        print(f"  seuil={thr:.2f} : Sens={tp/(tp+fn):.3f}  Spéc={tn/(tn+fp):.3f}")
    print(f"  AUC OOF poolée : {roc_auc_score(y[valid], oof[valid]):.4f}")

    # courbes
    import types
    a = types.SimpleNamespace(model="mednet", features=args.features, data=args.data, cv=args.cv)
    dl.plot_curves(hists, a)
    out_json = dl.CACHE_DIR / f"mednet_results_{args.data}.json"
    out_json.write_text(json.dumps(
        dict(label=f"MedNet ResNet-18 + {args.features}", data=args.data,
             provenance=dl.DATA_PROVENANCE[args.data], cv=args.cv,
             features=args.features, auc_mean=float(aucs.mean()), auc_std=float(aucs.std()),
             folds=[float(x) for x in aucs], fold_metadata=fold_metadata,
             preprocessing={"voxel_mask_fit": "not used", "dose_scaling_fit": "fit split only"},
             early_stopping_split=("stratified-and-group-disjoint" if args.cv == "group" else "stratified"),
             freeze_until=args.freeze_until, weights=weights_metadata), indent=2))
    print(f"  Sauvé : {out_json}")


if __name__ == "__main__":
    main()
