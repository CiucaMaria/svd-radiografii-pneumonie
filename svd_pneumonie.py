# %% [markdown]
# # Detectarea pneumoniei din radiografii toracice cu ajutorul SVD
#
# Proiect la disciplina *Matematici fundamentale pentru inteligență artificială* — Maria Ciuca
#
# **Ideea modelului.** Fiecare radiografie de 64 × 64 pixeli devine un vector din R^4096.
# Pentru fiecare clasă (normal / pneumonie) se calculează, prin descompunerea în valori
# singulare (SVD), un subspațiu de dimensiune mică ce descrie cel mai bine imaginile de
# antrenare ale clasei. O radiografie nouă este atribuită clasei al cărei subspațiu o
# reconstruiește cel mai bine, adică acolo unde reziduul proiecției ortogonale este minim.
#
# Rulare din terminal: `python svd_pneumonie.py` (figurile se salvează în folderul `figuri/`).

# %%
import hashlib
import os
import sys
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Setul de date PneumoniaMNIST, varianta de 64 x 64 pixeli (MedMNIST+, licență CC BY 4.0)
URL_DATE = "https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1"
MD5_DATE = "8f4eceb4ccffa70c672198ea285246c6"
FISIER_DATE = os.path.join("date", "pneumoniamnist_64.npz")
FOLDER_FIGURI = "figuri"

LATURA = 64                                # imaginile au LATURA x LATURA pixeli
NUME_CLASE = {0: "Normal", 1: "Pneumonie"}
K_MAX = 200                                # câți vectori singulari păstrăm cel mult
VALORI_K = np.arange(0, K_MAX + 1)         # valorile lui k încercate pe setul de validare

# Aspectul graficelor
CULOARE = {0: "#257de0", 1: "#f47230"}     # albastru = normal, portocaliu = pneumonie
TEXT, TEXT_SECUNDAR, GRILA = "#191919", "#666666", "#e6e6e6"
DIVERGENT = LinearSegmentedColormap.from_list("divergent", ["#1b64be", "#efefef", "#dc3c3d"])
SECVENTIAL = LinearSegmentedColormap.from_list("secvential", ["#ffffff", "#84b9f3", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": TEXT_SECUNDAR, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_SECUNDAR, "ytick.color": TEXT_SECUNDAR,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRILA, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "figure.dpi": 110,
})


# %% [markdown]
# ## 1. Datele
#
# Se descarcă fișierul `pneumoniamnist_64.npz` (aprox. 20 MB) și se verifică suma de
# control MD5, ca să fim siguri că avem exact fișierul publicat. Fiecare imagine este
# transformată într-un vector coloană cu valori în [0, 1], iar imaginile unei părți a
# setului (antrenare, validare, test) sunt așezate una lângă alta, ca într-o matrice
# X de dimensiune 4096 × n.

# %%
def descarca_date(cale=FISIER_DATE):
    """Descarcă setul de date dacă nu există deja local și verifică suma MD5."""
    if not os.path.exists(cale):
        os.makedirs(os.path.dirname(cale), exist_ok=True)
        print("Descarc PneumoniaMNIST (64x64) de pe Zenodo...")
        urllib.request.urlretrieve(URL_DATE, cale)
    with open(cale, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    if md5 != MD5_DATE:
        print("Atenție: suma MD5 diferă de cea publicată; fișierul poate fi altul.")
    return cale


def incarca_date(cale):
    """Întoarce un dicționar {parte: (X, y)}, cu imaginile pe coloanele lui X."""
    date = np.load(cale)
    seturi = {}
    for parte in ("train", "val", "test"):
        imagini = date[f"{parte}_images"].astype(np.float64) / 255.0   # (n, 64, 64)
        etichete = date[f"{parte}_labels"].ravel().astype(int)         # 0 = normal, 1 = pneumonie
        X = imagini.reshape(len(imagini), -1).T                        # (4096, n)
        seturi[parte] = (X, etichete)
    return seturi


cale = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".npz") else descarca_date()
seturi = incarca_date(cale)
X_antr, y_antr = seturi["train"]
X_val, y_val = seturi["val"]
X_test, y_test = seturi["test"]

for parte, (X, y) in seturi.items():
    print(f"{parte:5s}: {X.shape[1]:4d} imagini  (normal: {np.sum(y == 0):4d}, "
          f"pneumonie: {np.sum(y == 1):4d}),  dimensiune vector: {X.shape[0]}")


# %% [markdown]
# ## 2. Subspațiul fiecărei clase, obținut prin SVD
#
# Pentru clasa c se scade imaginea medie μ_c din fiecare coloană și se calculează SVD-ul
# redus al matricei centrate: X_c − μ_c 1ᵀ = U Σ Vᵀ. Coloanele lui U sunt ortonormate, iar
# primele k dintre ele formează o bază pentru subspațiul care aproximează cel mai bine
# imaginile clasei (teorema Eckart–Young).

# %%
def antreneaza_clasa(X):
    """Imaginea medie, vectorii singulari stângi și valorile singulare pentru o clasă."""
    mu = X.mean(axis=1, keepdims=True)
    U, s, _ = np.linalg.svd(X - mu, full_matrices=False)
    return {"mu": mu, "U": U[:, :K_MAX], "s": s}


modele = {c: antreneaza_clasa(X_antr[:, y_antr == c]) for c in (0, 1)}

for c, m in modele.items():
    energie = np.cumsum(m["s"] ** 2) / np.sum(m["s"] ** 2)
    k90, k95 = np.searchsorted(energie, 0.90) + 1, np.searchsorted(energie, 0.95) + 1
    print(f"{NUME_CLASE[c]:9s}: rang {np.sum(m['s'] > 1e-10)}, "
          f"90% din energie cu k = {k90}, 95% cu k = {k95}")


# %% [markdown]
# ## 3. Regula de decizie: reziduul proiecției ortogonale
#
# Pentru o imagine nouă z, proiecția pe subspațiul clasei este μ_c + U_k U_kᵀ (z − μ_c).
# Din teorema lui Pitagora (vectorul proiectat și reziduul sunt ortogonale) rezultă
#
#     r_c(z)² = ‖z − μ_c‖² − ‖U_kᵀ (z − μ_c)‖²,
#
# formulă care evită construirea matricei de proiecție de 4096 × 4096. Imaginea primește
# eticheta clasei cu reziduul mai mic. Pentru k = 0 regula devine „cea mai apropiată
# imagine medie”, ceea ce ne dă un punct de comparație simplu.

# %%
def reziduu(Z, model, k):
    """Distanța de la fiecare coloană a lui Z la subspațiul afin μ + span(u_1, ..., u_k)."""
    D = Z - model["mu"]
    C = model["U"][:, :k].T @ D                      # coordonatele în baza ortonormată
    r2 = np.sum(D ** 2, axis=0) - np.sum(C ** 2, axis=0)
    return np.sqrt(np.maximum(r2, 0.0))


def clasifica(Z, k):
    """1 (pneumonie) dacă subspațiul pneumoniei reconstruiește mai bine imaginea, altfel 0."""
    return (reziduu(Z, modele[1], k) < reziduu(Z, modele[0], k)).astype(int)


def indicatori(y, p):
    """Acuratețe, sensibilitate (pneumonii găsite) și specificitate (normale recunoscute)."""
    vp, fn = np.sum((y == 1) & (p == 1)), np.sum((y == 1) & (p == 0))
    vn, fp = np.sum((y == 0) & (p == 0)), np.sum((y == 0) & (p == 1))
    return {"acuratete": (vp + vn) / len(y), "sensibilitate": vp / (vp + fn),
            "specificitate": vn / (vn + fp), "matrice": np.array([[vn, fp], [fn, vp]])}


acur_val = np.array([indicatori(y_val, clasifica(X_val, k))["acuratete"] for k in VALORI_K])
acur_test = np.array([indicatori(y_test, clasifica(X_test, k))["acuratete"] for k in VALORI_K])

k_optim = int(VALORI_K[np.argmax(acur_val)])         # k se alege DOAR pe validare
rez_val = indicatori(y_val, clasifica(X_val, k_optim))
rez_test = indicatori(y_test, clasifica(X_test, k_optim))
rez_medie = indicatori(y_test, clasifica(X_test, 0))

print(f"k ales pe validare: {k_optim}  (acuratețe validare {rez_val['acuratete']:.3f})")
print(f"Test, k = {k_optim}: acuratețe {rez_test['acuratete']:.3f}, "
      f"sensibilitate {rez_test['sensibilitate']:.3f}, specificitate {rez_test['specificitate']:.3f}")
print(f"Test, k = 0 (doar imaginea medie): acuratețe {rez_medie['acuratete']:.3f}")
print("Matricea de confuzie pe test (rânduri = adevărat, coloane = prezis; normal, pneumonie):")
print(rez_test["matrice"])


# %% [markdown]
# ## 4. De ce greșește modelul la unele radiografii normale
#
# Două verificări simple: (1) cât de departe sunt radiografiile normale de subspațiul
# normal pe validare față de test; (2) cât detaliu fin are o imagine, măsurat prin
# suma diferențelor dintre fiecare pixel și cei patru vecini ai săi (media pătratică pe imagine).

# %%
def detaliu_fin(X):
    """Rădăcina mediei pătratelor lui (4 * pixel - suma celor 4 vecini), pentru fiecare imagine."""
    I = X.T.reshape(-1, LATURA, LATURA)
    L = 4 * I[:, 1:-1, 1:-1] - I[:, :-2, 1:-1] - I[:, 2:, 1:-1] - I[:, 1:-1, :-2] - I[:, 1:-1, 2:]
    return np.sqrt(np.mean(L ** 2, axis=(1, 2)))


for parte, (X, y) in seturi.items():
    print(f"{parte:5s}: {100 * np.mean(y == 0):.1f}% radiografii normale")
for parte, (X, y) in (("validare", (X_val, y_val)), ("test", (X_test, y_test))):
    print(f"Reziduul mediu al radiografiilor normale în subspațiul normal ({parte}): "
          f"{reziduu(X[:, y == 0], modele[0], k_optim).mean():.2f}")

d_antr, d_test = detaliu_fin(X_antr), detaliu_fin(X_test)
p_test = clasifica(X_test, k_optim)
print(f"Detaliu fin, antrenare: normal {d_antr[y_antr == 0].mean():.3f}, "
      f"pneumonie {d_antr[y_antr == 1].mean():.3f}")
print(f"Detaliu fin, normale din test: recunoscute corect {d_test[(y_test == 0) & (p_test == 0)].mean():.3f}, "
      f"confundate cu pneumonia {d_test[(y_test == 0) & (p_test == 1)].mean():.3f}")


# %% [markdown]
# ## 5. Figurile proiectului
#
# Figura 1: (a) energia păstrată E_k = (σ_1² + … + σ_k²) / (σ_1² + … + σ_r²);
# (b) acuratețea în funcție de k; (c) matricea de confuzie pe test pentru k ales pe validare.

# %%
def salveaza(fig, nume):
    """Salvează figura în folderul figuri/ (PNG, 300 dpi)."""
    os.makedirs(FOLDER_FIGURI, exist_ok=True)
    fig.savefig(os.path.join(FOLDER_FIGURI, nume + ".png"), dpi=300, bbox_inches="tight")


def fara_axe(axe):
    """Ascunde axele, grila și marginile pentru panourile care arată imagini."""
    for ax in np.ravel(axe):
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for margine in ax.spines.values():
            margine.set_visible(False)


def procent(x):
    """Număr scris cu virgulă zecimală, ca în limba română: 0.837 -> '83,7%'."""
    return f"{100 * x:.1f}%".replace(".", ",")


fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.5),
                                    gridspec_kw={"width_ratios": [1.2, 1.35, 0.85]})
# (a) energia păstrată
for c, m in modele.items():
    energie = np.cumsum(m["s"] ** 2) / np.sum(m["s"] ** 2)
    ax1.plot(np.arange(1, K_MAX + 1), 100 * energie[:K_MAX], color=CULOARE[c], label=NUME_CLASE[c])
    ax1.plot(k_optim, 100 * energie[k_optim - 1], "o", ms=4.5, color=CULOARE[c], mec="white", mew=1)
    ax1.annotate(procent(energie[k_optim - 1]), (k_optim, 100 * energie[k_optim - 1]),
                 xytext=(5, -11) if c == 0 else (-2, 5), ha="left" if c == 0 else "right",
                 textcoords="offset points", fontsize=7.5,
                 bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
ax1.axhline(90, color=TEXT_SECUNDAR, lw=0.8, ls="--")
ax1.text(K_MAX, 88.5, "90%", ha="right", va="top", fontsize=7.5, color=TEXT_SECUNDAR)
ax1.axvline(k_optim, color=TEXT_SECUNDAR, lw=0.8)
ax1.legend(frameon=False, loc="lower right", fontsize=7.5)
ax1.set(xlabel="numărul $k$ de componente", ylabel="energia păstrată (%)",
        title="(a) Energia păstrată $E_k$", ylim=(0, 100))

# (b) acuratețea în funcție de k
CUL_VAL, CUL_TEST = "#666666", "#6a4ce2"
ax2.plot(VALORI_K, 100 * acur_val, color=CUL_VAL, lw=1.3)
ax2.plot(VALORI_K, 100 * acur_test, color=CUL_TEST, lw=1.3)
ax2.axvline(k_optim, color=TEXT_SECUNDAR, lw=0.8, ls="--")
for serie, culoare, nume in ((acur_val, CUL_VAL, "validare"), (acur_test, CUL_TEST, "test")):
    ax2.plot(k_optim, 100 * serie[k_optim], "o", ms=4.5, color=culoare, mec="white", mew=1)
    if nume == "validare":
        ax2.annotate(procent(serie[k_optim]), (k_optim, 100 * serie[k_optim]), xytext=(-5, 5),
                     textcoords="offset points", ha="right", fontsize=7.5)
    else:  # sub curba de test, legată de punct printr-o linie fină
        ax2.annotate(procent(serie[k_optim]), (k_optim, 100 * serie[k_optim]), xytext=(8, -21),
                     textcoords="offset points", ha="left", fontsize=7.5,
                     arrowprops=dict(arrowstyle="-", color=TEXT_SECUNDAR, lw=0.6, shrinkA=1, shrinkB=3))
    ax2.text(K_MAX + 3, 100 * serie[-1], nume, va="center", fontsize=7.5, color=TEXT)
ax2.plot(0, 100 * acur_test[0], "o", ms=4, color=CUL_TEST, mec="white", mew=1)
ax2.annotate(f"$k = 0$: {procent(acur_test[0])}", (0, 100 * acur_test[0]), xytext=(5, -3),
             textcoords="offset points", fontsize=7.5,
             bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
ax2.set_xlim(-4, K_MAX + 38)
ax2.set(xlabel="numărul $k$ de vectori singulari pe clasă", ylabel="acuratețe (%)",
        title="(b) Acuratețea în funcție de $k$", ylim=(74, 99))

# (c) matricea de confuzie pe test
M = rez_test["matrice"]
ax3.imshow(M, cmap=SECVENTIAL, vmin=0, vmax=M.max() * 1.15)
for i in range(2):
    for j in range(2):
        ax3.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                 color="white" if M[i, j] > 0.6 * M.max() else TEXT)
ax3.set_xticks([0, 1], ["normal", "pneum."])
ax3.set_yticks([0, 1], ["normal", "pneum."])
ax3.set(xlabel="eticheta prezisă", ylabel="eticheta reală", title=f"(c) Test, $k = {k_optim}$")
ax3.grid(False)
for margine in ax3.spines.values():
    margine.set_visible(False)
fig.tight_layout(w_pad=1.2)
salveaza(fig, "fig1_energie_si_acuratete")


# %% [markdown]
# Figura 2: imaginea medie a fiecărei clase și primii trei vectori singulari stângi,
# readuși la forma 64 × 64 („eigen-plămâni”); roșu = valori pozitive, albastru = negative.
# Ultimul panou arată diferența dintre cele două imagini medii.

# %%
def ca_imagine(v):
    return np.asarray(v).reshape(LATURA, LATURA)


fig = plt.figure(figsize=(7.2, 3.15))
grila = fig.add_gridspec(2, 5, wspace=0.08, hspace=0.25)
for rand, c in enumerate((0, 1)):
    ax = fig.add_subplot(grila[rand, 0])
    ax.imshow(ca_imagine(modele[c]["mu"]), cmap="gray", vmin=0, vmax=1)
    fara_axe(ax)
    ax.set_ylabel(NUME_CLASE[c], fontsize=9)
    if rand == 0:
        ax.set_title("imaginea medie $\\mu$")
    for j in range(3):
        u = ca_imagine(modele[c]["U"][:, j])
        lim = np.abs(u).max()
        ax = fig.add_subplot(grila[rand, j + 1])
        ax.imshow(u, cmap=DIVERGENT, vmin=-lim, vmax=lim)
        fara_axe(ax)
        if rand == 0:
            ax.set_title(f"$u_{j + 1}$")
dif = ca_imagine(modele[1]["mu"] - modele[0]["mu"])
lim = np.abs(dif).max()
ax = fig.add_subplot(grila[:, 4])
ax.imshow(dif, cmap=DIVERGENT, vmin=-lim, vmax=lim)
ax.set_title("$\\mu_{\\mathrm{pneumonie}} - \\mu_{\\mathrm{normal}}$")
fara_axe(ax)
salveaza(fig, "fig2_medii_si_vectori_singulari")


# %% [markdown]
# Figura 3: cum ia modelul decizia pentru o radiografie cu pneumonie din setul de test.
# Imaginea este reconstruită în ambele subspații (cu k ales pe validare). Ultimul panou
# arată, pixel cu pixel, (z − ẑ_normal)² − (z − ẑ_pneumonie)²: suma acestor valori este
# exact r_normal² − r_pneumonie², deci roșul „votează” pentru pneumonie, iar albastrul
# pentru normal. Schimbând `clasa_exemplu` în 0 se obține același desen pentru o
# radiografie normală.

# %%
def reconstructie(z, model, k):
    U = model["U"][:, :k]
    return model["mu"][:, 0] + U @ (U.T @ (z - model["mu"][:, 0]))


clasa_exemplu = 1
p_test = clasifica(X_test, k_optim)
marja = np.abs(reziduu(X_test, modele[0], k_optim) - reziduu(X_test, modele[1], k_optim))
corecte = np.where((y_test == clasa_exemplu) & (p_test == clasa_exemplu))[0]
idx = corecte[np.argsort(marja[corecte])[len(corecte) // 2]]       # un caz tipic, nu unul extrem

z = X_test[:, idx]
rec = {c: reconstructie(z, modele[c], k_optim) for c in (0, 1)}
r = {c: np.linalg.norm(z - rec[c]) for c in (0, 1)}
zec = {c: f"{r[c]:.2f}".replace(".", "{,}") for c in (0, 1)}        # virgulă zecimală
vot = (z - rec[0]) ** 2 - (z - rec[1]) ** 2
lim = np.abs(vot).max()
eticheta = "pneumonie" if r[1] < r[0] else "normal"
panouri = [(z, "gray", 0, 1, f"radiografia $z$ (test)\nreală: {NUME_CLASE[y_test[idx]].lower()}"),
           (rec[0], "gray", 0, 1, f"$\\hat{{z}}$ în subspațiul normal\n$r_{{\\mathrm{{normal}}}} = {zec[0]}$"),
           (rec[1], "gray", 0, 1, f"$\\hat{{z}}$ în subspațiul pneumoniei\n$r_{{\\mathrm{{pneumonie}}}} = {zec[1]}$"),
           (vot, DIVERGENT, -lim, lim, f"contribuția pixelilor\ndecizie: {eticheta}")]
fig, axe = plt.subplots(1, 4, figsize=(7.2, 2.25))
for ax, (img, cmap, vmin, vmax, titlu) in zip(axe, panouri):
    ax.imshow(ca_imagine(img), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(titlu, fontsize=8.5)
fara_axe(axe)
fig.tight_layout()
salveaza(fig, "fig3_decizia_prin_reziduu")

plt.show()
