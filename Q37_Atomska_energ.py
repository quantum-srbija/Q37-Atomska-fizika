#!/usr/bin/env python3

"""
Q37 Atomska fizika — energetski nivoi, ladder operatori, selekciona pravila
(kvantnooptička / harmonic-oscillator reprezentacija nad 6-qubit Fock
prostorom) — čisto kvantno.

Paradigma:
  Atomska fizika se gradi oko dva osnovna koncepta:
    1) KVANTOVANI ENERGETSKI NIVOI  |n⟩,  n = 0, 1, 2, ...
    2) LADDER OPERATORI  a†, a   koji penju / spuštaju po nivoima
                  a†|n⟩ = √(n+1) |n+1⟩
                  a |n⟩ = √n     |n-1⟩
    3) SELEKCIONA PRAVILA (dipolna, parity) koja ograničavaju dozvoljene
       prelaze između nivoa.

  Koherentno stanje |α⟩ ≡ D(α) |0⟩, gde je displacement operator
                  D(α) = exp(α a† - α* a),
  prirodni je kvantni objekat atomske / optičke fizike — mimikrira klasičnu
  oscilaciju uz minimalnu neodređenost, sa amplitude distribucijom u bazisu
  |n⟩ Poisson-ovog oblika:
                  |⟨n|α⟩|² = e^{-|α|²} · |α|^{2n} / n!

Mapiranje na loto:
  6-qubit registar = truncated Fock prostor dim 64, n ∈ [0, 63].
  Za svaku poziciju i ∈ {1..7}, j_target iz kombinatorne order-statistike
  (non-freq) odgovara SREDNJOJ ENERGIJI ⟨n⟩_α = |α|² pa se bira
                  α = √(j_target) ∈ R₊.
  Displacement D(α) nad |0⟩ daje koherentno stanje |α⟩ čija je Born
  distribucija oko j_target (širina √(j_target)).

Selekciono pravilo (dipolna parity konzervacija):
  Prelaz |0⟩ → |n⟩ preko VIŠE dipolnih fotona (svaki Δn = ±1, rezultanta
  |Δn| ≤ broj fotona sa istim parity-om); očekivana paritetnost konačnog
  stanja mora biti ista kao početnog plus zbirni parity dipolnih koraka.
  Za cilj n = j_target počevši od n = 0, konačni n MORA imati parity =
  parity(j_target). Implementira se kao projekcija na podprostor |Parity⟩ = σ:
                  Π_σ = Σ_{n: n mod 2 = σ}  |n⟩⟨n|
  sa σ = j_target mod 2.

Predikcija (Born sempling iz selekciono-dozvoljene distribucije):
  |ψ⟩ = D(α) |0⟩
  p(n) = |⟨n|ψ⟩|²
  Π_σ mask + validity mask (num > prev_pick, num ∈ [i, i + 32], n < POS_RANGE)
  → renormalize → numpy.default_rng(SEED).choice → Num_i = i + n.

(fit): harmonic-oscillator ladder + koherentno stanje direktno daje
peak-ovanu distribuciju oko j_target bez linearne skale (Poisson-ov kvantni
širenje), a dipolna parity selekcija je POZITIVAN strukturalni filter koji
obara polovinu kandidat-ja deterministički (strukturalna korisnost, ne
klasifikacija). 6-qubit Fock prostor je jasno ograničen n ≤ 63 < 64.
NQ = 6 qubit-a po poziciji; reciklirani registar.


Okruženje: Python 3.11.13, qiskit 1.4.4, macOS M1, seed = 39.
CSV = /data/loto7hh_4602_k32.csv
CSV u celini (S̄ kao info).
DeprecationWarning / FutureWarning se gase.
"""


from __future__ import annotations

import csv
import math
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass

from scipy.linalg import expm


# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass


# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4602_k32.csv")
N_NUMBERS = 7
N_MAX = 39

NQ = 6                              
DIM = 1 << NQ                       # 64 = truncated Fock dim
POS_RANGE = 33                      # Num_i ∈ [i, i + 32]


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def sort_rows_asc(H: np.ndarray) -> np.ndarray:
    return np.sort(H, axis=1)


# =========================
# Structural target (bez frekvencije)
# =========================
def target_num_structural(position_1based: int, prev_pick: int) -> float:
    denom = float(N_NUMBERS - position_1based + 2)
    return float(prev_pick) + float(N_MAX - prev_pick) / denom


def compute_j_target(position_1based: int, prev_pick: int) -> Tuple[int, float]:
    target = target_num_structural(position_1based, prev_pick)
    j = int(round(target)) - position_1based
    j = max(0, min(POS_RANGE - 1, j))
    return j, target


# =========================
# Truncated ladder operators na 6-qubit Fock prostoru
# =========================
def build_ladder_operators() -> Tuple[np.ndarray, np.ndarray]:
    a = np.zeros((DIM, DIM), dtype=np.complex128)
    for n in range(1, DIM):
        a[n - 1, n] = math.sqrt(float(n))
    a_dag = a.conj().T
    return a, a_dag


A_OP, A_DAG_OP = build_ladder_operators()


# =========================
# Displacement operator D(α) = exp(α a† − α* a)
# =========================
def displacement_operator(alpha: complex) -> np.ndarray:
    generator = alpha * A_DAG_OP - alpha.conjugate() * A_OP
    return expm(generator)


# =========================
# Koherentno stanje |α⟩ = D(α) |0⟩   (primenom D na |0⟩ = prva kolona D)
# =========================
def coherent_state(alpha: complex) -> np.ndarray:
    D = displacement_operator(alpha)
    psi = D[:, 0].copy()
    n = np.linalg.norm(psi)
    if n > 0:
        psi /= n
    return psi


# =========================
# Selekciono pravilo (parity) i validity mask
# =========================
def selection_and_validity_mask(
    j_target: int, position_1based: int, prev_pick: int
) -> np.ndarray:
    sigma = j_target % 2
    mask = np.zeros(DIM, dtype=np.float64)
    for n in range(DIM):
        if n >= POS_RANGE:
            continue
        if n % 2 != sigma:
            continue
        num = position_1based + n
        if 1 <= num <= N_MAX and num > prev_pick:
            mask[n] = 1.0
    return mask


# =========================
# Predikcija jedne pozicije
# =========================
def atom_pick_one_position(
    position_1based: int,
    prev_pick: int,
    rng: np.random.Generator,
) -> Tuple[int, int, float, float, float, int]:
    j_target, target = compute_j_target(position_1based, prev_pick)
    alpha_mag = math.sqrt(float(j_target))
    alpha = complex(alpha_mag, 0.0)

    psi = coherent_state(alpha)
    probs_all = (np.abs(psi) ** 2).real
    sigma = j_target % 2

    mask = selection_and_validity_mask(j_target, position_1based, prev_pick)
    probs_valid = probs_all * mask
    s = float(probs_valid.sum())

    if s < 1e-15:
        # Fallback: ako parity+validity maska ne ostavlja dozvoljene n,
        # odustajemo od parity pravila i koristimo samo validity (atomski
        # ekvivalent prinuđene off-parity kaskade višeg reda).
        fallback = np.zeros(DIM, dtype=np.float64)
        for n in range(POS_RANGE):
            num = position_1based + n
            if 1 <= num <= N_MAX and num > prev_pick:
                fallback[n] = 1.0
        probs_valid = probs_all * fallback
        s = float(probs_valid.sum())
        if s < 1e-15:
            for n in range(POS_RANGE):
                num = position_1based + n
                if 1 <= num <= N_MAX and num > prev_pick:
                    return num, j_target, target, alpha_mag, 0.0, sigma
            return (
                max(prev_pick + 1, position_1based),
                j_target,
                target,
                alpha_mag,
                0.0,
                sigma,
            )

    probs_valid /= s
    n_sampled = int(rng.choice(DIM, p=probs_valid))
    num = position_1based + n_sampled
    return num, j_target, target, alpha_mag, float(probs_valid[n_sampled]), sigma


# =========================
# Autoregresivni run — 7 pozicija (reciklirani 6-qubit Fock prostor)
# =========================
def run_atom_autoregressive() -> List[int]:
    rng = np.random.default_rng(SEED)
    picks: List[int] = []
    prev_pick = 0

    for i in range(1, N_NUMBERS + 1):
        num, j_t, target, alpha_mag, p_samp, sigma = atom_pick_one_position(
            i, prev_pick, rng
        )
        picks.append(int(num))
        parity_str = "even" if sigma == 0 else "odd"
        print(
            f"  [pos {i}]  target={target:.3f}  j_target={j_t:2d}  "
            f"α=√j_t={alpha_mag:.3f}  parity={parity_str}  "
            f"P(sample)={p_samp:.4f}  num={num:2d}"
        )
        prev_pick = int(num)

    return picks


# =========================
# Main
# =========================
def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Nema CSV: {CSV_PATH}")

    H = load_rows(CSV_PATH)
    H_sorted = sort_rows_asc(H)
    S_bar = float(H_sorted.sum(axis=1).mean())

    print("=" * 84)
    print("Q37 Atomska fizika — ladder operatori, koherentno stanje, selekciona pravila")
    print("=" * 84)
    print(f"CSV:            {CSV_PATH}")
    print(f"Broj redova:    {H.shape[0]}")
    print(f"Qubit budget:   {NQ} po poziciji  (Fock dim={DIM})")
    print(f"Ladder:         a†|n⟩ = √(n+1)|n+1⟩,  a|n⟩ = √n|n-1⟩")
    print(f"Displacement:   D(α) = exp(α a† - α* a),  α = √(j_target) ∈ R₊")
    print(f"Selekciono pr.: parity(n) = parity(j_target)  (dipolna konzervacija)")
    print(f"Srednja suma S̄: {S_bar:.3f}  (CSV info, nije driver)")
    print(f"Seed:           {SEED}")
    print()
    print("Pokretanje atomske kaskade (displacement → selekcija → Born sempling):")

    picks = run_atom_autoregressive()

    n_odd = sum(1 for v in picks if v % 2 == 1)
    gaps = [picks[i + 1] - picks[i] for i in range(N_NUMBERS - 1)]

    print()
    print("=" * 84)
    print("REZULTAT Q37 (NEXT kombinacija)")
    print("=" * 84)
    print(f"Suma:  {sum(picks)}   (S̄={S_bar:.2f})")
    print(f"#odd:  {n_odd}")
    print(f"Gaps:  {gaps}")
    print(f"Predikcija NEXT: {picks}")


if __name__ == "__main__":
    main()



"""
====================================================================================
Q37 Atomska fizika — ladder operatori, koherentno stanje, selekciona pravila
====================================================================================
CSV:            /data/loto7hh_4602_k32.csv
Broj redova:    4602
Qubit budget:   6 po poziciji  (Fock dim=64)
Ladder:         a†|n⟩ = √(n+1)|n+1⟩,  a|n⟩ = √n|n-1⟩
Displacement:   D(α) = exp(α a† - α* a),  α = √(j_target) ∈ R₊
Selekciono pr.: parity(n) = parity(j_target)  (dipolna konzervacija)
Srednja suma S̄: 140.509  (CSV info, nije driver)
Seed:           39

Pokretanje atomske kaskade (displacement → selekcija → Born sempling):
  [pos 1]  target=4.875  j_target= 4  α=√j_t=2.000  parity=even  P(sample)=0.3906  num= 5
  [pos 2]  target=9.857  j_target= 8  α=√j_t=2.828  parity=even  P(sample)=0.2855  num=10
  [pos 3]  target=14.833  j_target=12  α=√j_t=3.464  parity=even  P(sample)=0.1398  num=11
  [pos 4]  target=16.600  j_target=13  α=√j_t=3.606  parity=odd  P(sample)=0.2187  num=15
  [pos 5]  target=21.000  j_target=16  α=√j_t=4.000  parity=even  P(sample)=0.1841  num=23
  [pos 6]  target=28.333  j_target=22  α=√j_t=4.690  parity=even  P(sample)=0.1306  num=32
  [pos 7]  target=35.500  j_target=29  α=√j_t=5.385  parity=odd  P(sample)=0.3364  num=34

====================================================================================
REZULTAT Q37 (NEXT kombinacija)
====================================================================================
Suma:  130   (S̄=140.51)
#odd:  4
Gaps:  [5, 1, 4, 8, 9, 2]
Predikcija NEXT: [5, 10, 11, 15, 23, 32, 34]
"""



"""
REZULTAT — Q37 Atomska fizika (ladder, koherentno stanje, parity selekcija)
-----------------------------------------------------------------------
(Popunjava se iz printa main()-a nakon pokretanja.)

Koncept:
  • Čisto kvantno: truncated Fock prostor, unitarni displacement
    generisan ladder operatorima, Born sempling iz amplituda.
  • Atomska paradigma: energetski nivoi |n⟩, ladder a/a†, dipolna parity
    selekcija — sve direktno preslikava iz atomske / kvantnooptičke fizike.
  • NQ = 6 qubit-a po poziciji; Fock dim = 64; reciklirani prostor.
  • fiksiran deterministički α = √(j_target) + seeded RNG
    za Born sempling.

Tehnike:
  • Truncated ladder operatori a, a† na dim-64 Fock prostoru.
  • Displacement D(α) = exp(α a† - α* a) preko scipy.linalg.expm.
  • Koherentno stanje |α⟩ = D(α)|0⟩ sa Poisson-ovom amplitude distribucijom.
  • Parity selekciono pravilo (dipolna kaskada): n ≡ j_target (mod 2).
  • Born sempling iz uslovne (parity + validity) normalizovane distribucije.
"""
