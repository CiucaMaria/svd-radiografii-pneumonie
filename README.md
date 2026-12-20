# Detectarea pneumoniei pe radiografii toracice cu SVD

Proiect la disciplina *Matematici fundamentale pentru inteligență artificială* (anul I), realizat de **Maria Ciuca**.

Proiectul verifică dacă diferența dintre o radiografie toracică normală și una cu pneumonie poate fi surprinsă doar cu algebră liniară, fără rețele neuronale. Lucrarea completă, cu partea teoretică și interpretarea rezultatelor, se află în [`docs/proiect_SVD_Maria_Ciuca.pdf`](docs/proiect_SVD_Maria_Ciuca.pdf).

## Ideea pe scurt

O radiografie de 64 × 64 pixeli devine un vector din R^4096. Pentru fiecare clasă (normal și pneumonie) se scade imaginea medie și se calculează descompunerea în valori singulare (SVD) a matricei de antrenare. Primii *k* vectori singulari stângi formează subspațiul care aproximează cel mai bine imaginile clasei, conform teoremei Eckart–Young.

O radiografie nouă *z* este proiectată ortogonal pe ambele subspații și primește eticheta clasei care o reconstruiește cu eroarea cea mai mică:

```
r_c(z)² = ‖z − μ_c‖² − ‖U_kᵀ (z − μ_c)‖²
```

Singurul parametru, numărul *k*, se alege pe setul de validare. Setul de test se folosește o singură dată, la final.

## Rezultate

| Indicator | Valoare |
|---|---|
| *k* ales pe validare | 40 |
| Acuratețe pe validare | 96,0% |
| Acuratețe pe test | 83,7% |
| Sensibilitate pe test (pneumonii detectate) | 98,5% (384 din 390) |
| Specificitate pe test (radiografii normale recunoscute) | 59,0% (138 din 234) |
| Acuratețe pe test pentru *k* = 0 (doar imaginea medie) | 75,5% |

Specificitatea mai mică pe test este discutată în secțiunea 4 a lucrării.

![Energia păstrată, acuratețea în funcție de k și matricea de confuzie](figuri/fig1_energie_si_acuratete.png)

![Imaginile medii și primii vectori singulari ai fiecărei clase](figuri/fig2_medii_si_vectori_singulari.png)

![Decizia modelului pentru o radiografie cu pneumonie din setul de test](figuri/fig3_decizia_prin_reziduu.png)

## Structura depozitului

```
svd-radiografii-pneumonie/
├── README.md               descrierea proiectului (acest fișier)
├── svd_pneumonie.py        tot codul: date, SVD, clasificare, figuri
├── analiza_svd.ipynb       același cod, ca notebook Jupyter, cu rezultatele afișate
├── requirements.txt        bibliotecile necesare
├── .gitignore              fișierele care nu se urcă pe GitHub
├── figuri/                 cele 3 grafice din lucrare
└── docs/
    └── proiect_SVD_Maria_Ciuca.pdf
```

## Cum se rulează

Este nevoie de Python 3 și de două biblioteci, NumPy și Matplotlib:

```
pip install -r requirements.txt
python svd_pneumonie.py
```

La prima rulare, scriptul descarcă setul de date (aproximativ 20 MB) în folderul `date/` și verifică suma de control MD5. Rularea completă durează de obicei sub un minut pe un laptop obișnuit, iar figurile se salvează în `figuri/`. Codul a fost testat cu Python 3.13, NumPy 2.5 și Matplotlib 3.11.

Notebook-ul `analiza_svd.ipynb` se poate deschide direct pe GitHub, unde rezultatele apar gata calculate, sau în Google Colab (*File → Open notebook → GitHub*, apoi se lipește linkul acestui depozit).

## Datele

Se folosește PneumoniaMNIST, în varianta de 64 × 64 pixeli din colecția MedMNIST+ (Zenodo, [doi:10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652), licență CC BY 4.0). Setul provine din radiografiile toracice pediatrice publicate de Kermany et al. (2018) și are împărțirea oficială: 4.708 imagini pentru antrenare, 524 pentru validare și 624 pentru test. Fișierul de date nu este inclus în depozit, pentru că scriptul îl descarcă automat.

## Bibliografie

- Covei, D.-P. (2015). *Elemente de Algebră liniară*. București: Editura ASE.
- Kermany, D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.e9.
- Strang, G. (2023). *Introduction to Linear Algebra* (ed. a 6-a). Wellesley, MA: Wellesley-Cambridge Press.
- Yang, J. et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.
- Yang, J. et al. (2024). [MedMNIST+] 18x standardized datasets for 2D and 3D biomedical image classification with multiple size options: 28 (MNIST-like), 64, 128, and 224 (versiunea 3.0) [set de date]. Zenodo. https://doi.org/10.5281/zenodo.10519652
