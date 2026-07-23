"""
render_activation_fig.py — rendu de la carte d'activation du modèle.

Régénère la figure à partir des données en cache (pas de ré-entraînement) :
  - DL/cache/activation_map_best.npy  (Grad-CAM moyen, 47x47x32)
  - DL/cache/grids_best.npz           (grilles de dose -> dose moyenne + masque cœur)

Ces caches appartiennent au pipeline historique guidé par la dose. La figure
est donc préliminaire. Grad-CAM montre l'activation du modèle et ne localise ni
une cause biologique, ni une région causale du risque cardiaque.

Corrige le défaut visuel de la version précédente (fonds NOIRS hors-cœur) :
fond BLANC opaque partout, voxels hors-cœur masqués en blanc. La variante, le
dossier de cache et la sortie peuvent être précisés en ligne de commande.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--variant",
    choices=("best", "mask"),
    default="best",
    help="Historical cache variant to render.",
)
parser.add_argument(
    "--cache-dir",
    type=Path,
    default=ROOT / "DL/cache",
    help="Directory containing activation_map_<variant>.npy and grids_<variant>.npz.",
)
parser.add_argument(
    "--output",
    type=Path,
    help="PNG output path (defaults to reports/figures/dl_carte_activation_<variant>.png).",
)
args = parser.parse_args()

cache_dir = args.cache_dir.expanduser().resolve()
cam = np.load(cache_dir / f"activation_map_{args.variant}.npy")
grids = np.load(
    cache_dir / f"grids_{args.variant}.npz", allow_pickle=True
)["grids"]
dose_mean = grids.mean(axis=0)
heart = dose_mean > 0
cx, cy, cz = [int(round(np.average(np.where(heart)[k]))) for k in range(3)]

planes = [("Axial",    lambda a: a[:, :, cz].T),
          ("Coronal",  lambda a: a[:, cy, :].T),
          ("Sagittal", lambda a: a[cx, :, :].T)]

gray = matplotlib.colormaps["gray"].copy();  gray.set_bad("white")
turbo = matplotlib.colormaps["turbo"].copy(); turbo.set_bad("white")

def mask_outside(slc, heart_slc):
    out = slc.astype(float).copy()
    out[heart_slc < 0.5] = np.nan          # hors-cœur -> NaN -> blanc
    return out

fig, axes = plt.subplots(2, 3, figsize=(8.8, 4.4), facecolor="white",
                         gridspec_kw={"hspace": 0.04, "wspace": 0.03})
vmax = float(cam.max())
im = None
for j, (name, sl) in enumerate(planes):
    hs = sl(heart.astype(float))
    d = mask_outside(sl(dose_mean), hs)
    c = mask_outside(sl(cam), hs)
    axes[0, j].imshow(d, cmap=gray, origin="lower")
    axes[0, j].set_title(name, fontsize=11, pad=3)   # plan = en-tête de colonne
    im = axes[1, j].imshow(c, cmap=turbo, origin="lower", vmin=0, vmax=vmax)
    for r in (0, 1):
        axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
        for s in axes[r, j].spines.values():
            s.set_visible(False)

# Étiquettes de ligne (à gauche), sans recouvrement
axes[0, 0].set_ylabel("Dose moyenne", fontsize=10.5)
axes[1, 0].set_ylabel("Activation\ndu modèle", fontsize=10.5)

cbar = fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.022, pad=0.015)
cbar.set_label("activation (norm.)", fontsize=9)
cbar.ax.tick_params(labelsize=8)
status = (
    "ancien recalage guidé par la dose"
    if args.variant == "best"
    else "artefact partiel ; cohorte anatomique complète non recalculée"
)
fig.suptitle(
    f"Activation du modèle — calcul préliminaire (Grad-CAM 3D)\n{status}",
    fontsize=11,
    y=0.94,
)
fig.subplots_adjust(top=0.72)

out = args.output or (
    ROOT / "reports/figures" / f"dl_carte_activation_{args.variant}.png"
)
out = out.expanduser().resolve()
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(
    out,
    dpi=160,
    bbox_inches="tight",
    pad_inches=0.15,
    facecolor="white",
)
plt.close(fig)

# Aplatir l'alpha sur fond blanc -> PNG RGB opaque (aucun rendu sombre possible)
img = Image.open(out).convert("RGBA")
bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
Image.alpha_composite(bg, img).convert("RGB").save(out)
print("OK ->", out, Image.open(out).mode, Image.open(out).size)
