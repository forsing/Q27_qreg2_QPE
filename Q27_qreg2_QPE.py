#!/usr/bin/env python3
"""
Q27 Kvantna regresija (2/5) — tehnika: QPE spektralna regresija
(čisto kvantno: Quantum Phase Estimation + ancilla-kontrolisana spektralna filtracija
A^β aplikovana na b, BEZ klasične regresije, bez iterativne optimizacije).

Koncept:
  Umesto rešavanja A·w = b (kao u Q26 HHL), QPE regresija estimira eigenvalue
  spektar Hermitske matrice A i primenjuje POLINOMNU/STEPENU transformaciju u
  eigenbazi:
        |ψ_x⟩ ∝ A^β · |ψ_b⟩,   β > 0  (spektralna emphasis/filter).

  Razlika u odnosu na Q26 (HHL):
    Q26: ancilla rotacija Ry(2·arcsin(C/λ))  → INVERZIJA eigenvalue-a (A⁻¹·b).
    Q27: ancilla rotacija Ry(2·arcsin(C·λ^β)) → EMPHASIS eigenvalue-a (A^β·b).
  Isto „kostur" (QPE + ancilla + QPE†), ali drugačija funkcija spektra:
  β = 1 daje A·b (forward), β = 0.5 daje A^(1/2)·b (geometric), β = 2 daje A²·b.

Kolo (nq_b + n_phase + 1 qubit-a):
  1) StatePreparation(|b⟩) na b-registar.
  2) QPE za U = e^{iAt}: H^⊗n_phase → controlled-U^(2^k) → inverzna QFT.
     Phase-registar hvata λ_i eigenvalue za svaki |v_i⟩ u dekompoziciji |ψ_b⟩.
  3) Controlled ancilla rotacija Ry(2·arcsin(C·λ_j^β)) sa ctrl_state=j na phase-reg.
     Pojačava amplitudu u eigenvektoru |v_i⟩ proporcionalno λ_i^β.
  4) Inverzna QPE (QFT + inv controlled-U power-i + H^⊗n_phase).
  5) Post-selekcija anc=1 ∧ ph=0 → b-registar drži A^β·|ψ_b⟩ (normalizovano).
  6) Amplitude → bias_39 → TOP-7 = NEXT.

A matrica (ista kao u Q26 radi konzistentnosti Hermitske strukture):
  A = P + diag(freq_csv) + α·I (padded na 2^nq_b, skalirana eigenvalue u (0, 0.5]).
b = amp_from_freq(freq_csv, nq_b).

Razlika od Q26:
  Q26 (HHL) je INVERZNA spektralna funkcija (rešava linearni sistem).
  Q27 (QPE regresija) je POZITIVNO-STEPENA spektralna funkcija (polinomna regresija
  preko eigenvalue-a; „principal component emphasis" u spektralnom bazisu).

Sve deterministički: seed=39; A, b iz CELOG CSV-a (pravilo 10).
Deterministička grid-optimizacija (n_phase, α, β) po cos(bias_39, freq_csv).

Okruženje: Python 3.11.13, qiskit 1.4.4, qiskit-machine-learning 0.8.3, macOS M1 (vidi README.md).
"""

from __future__ import annotations

import csv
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

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import StatePreparation, QFT, UnitaryGate
from qiskit.quantum_info import Statevector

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
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4600_k31.csv")
N_NUMBERS = 7
N_MAX = 39

NQ_B = 6
GRID_PHASE = (4, 5)
GRID_ALPHA = (0.5, 1.0)
GRID_BETA = (0.5, 1.0, 2.0)
T_QPE = 2.0 * np.pi


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def freq_vector(H: np.ndarray) -> np.ndarray:
    c = np.zeros(N_MAX, dtype=np.float64)
    for v in H.ravel():
        if 1 <= v <= N_MAX:
            c[int(v) - 1] += 1.0
    return c


def amp_from_freq(f: np.ndarray, nq: int) -> np.ndarray:
    dim = 2 ** nq
    edges = np.linspace(0, N_MAX, dim + 1, dtype=int)
    amp = np.array(
        [float(f[edges[i] : edges[i + 1]].mean()) if edges[i + 1] > edges[i] else 0.0 for i in range(dim)],
        dtype=np.float64,
    )
    amp = np.maximum(amp, 0.0)
    n2 = float(np.linalg.norm(amp))
    if n2 < 1e-18:
        amp = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
    else:
        amp = amp / n2
    return amp


# =========================
# Konstrukcija Hermitske matrice A (CELI CSV)
# =========================
def pair_matrix(H: np.ndarray) -> np.ndarray:
    P = np.zeros((N_MAX, N_MAX), dtype=np.float64)
    for row in H:
        for a in row:
            for b in row:
                if a != b and 1 <= a <= N_MAX and 1 <= b <= N_MAX:
                    P[a - 1, b - 1] += 1.0
    return P


def build_matrix_A(H: np.ndarray, nq: int, alpha: float) -> Tuple[np.ndarray, float]:
    P = pair_matrix(H)
    f = freq_vector(H)
    f_mean = float(f.mean()) + 1e-18
    P_n = P / f_mean
    D = np.diag(f / f_mean)
    A = P_n + D + float(alpha) * np.eye(N_MAX)

    dim = 2 ** nq
    A_pad = float(alpha) * np.eye(dim, dtype=np.float64)
    A_pad[:N_MAX, :N_MAX] = A

    eigs = np.linalg.eigvalsh(A_pad)
    max_abs = float(max(abs(eigs.max()), abs(eigs.min())))
    scale = max_abs * 2.0 if max_abs > 0 else 1.0
    A_scaled = A_pad / scale
    return A_scaled, scale


def matrix_exp_hermitian(A: np.ndarray, t: float) -> np.ndarray:
    eigs, V = np.linalg.eigh(A)
    diag_exp = np.exp(1j * eigs * t)
    U = V @ np.diag(diag_exp) @ V.conj().T
    return U


# =========================
# QPE regresija kolo
# Registri: b (nq_b), phase (n_phase), anc (1) — qiskit little-endian.
# Spektralna funkcija: f(λ) = C · λ^β  (β > 0 = EMPHASIS).
# =========================
def build_qpe_regression_circuit(
    A_scaled: np.ndarray,
    b_amp: np.ndarray,
    n_b: int,
    n_phase: int,
    t: float,
    beta: float,
) -> Tuple[QuantumCircuit, float]:
    b_reg = QuantumRegister(n_b, name="b")
    ph_reg = QuantumRegister(n_phase, name="p")
    anc = QuantumRegister(1, name="a")
    qc = QuantumCircuit(b_reg, ph_reg, anc)

    qc.append(StatePreparation(b_amp.tolist()), b_reg)

    qc.h(ph_reg)
    for k in range(n_phase):
        U_pow = matrix_exp_hermitian(A_scaled, t * (2 ** k))
        U_gate = UnitaryGate(U_pow, label=f"U^{2**k}")
        cU = U_gate.control(1)
        qc.append(cU, [ph_reg[k]] + list(b_reg))
    qc.append(QFT(n_phase, inverse=True, do_swaps=True), ph_reg)

    lambda_vals = np.array(
        [(j / float(2 ** n_phase)) * (2.0 * np.pi / t) for j in range(2 ** n_phase)],
        dtype=np.float64,
    )
    lambda_pow = np.where(lambda_vals > 0, lambda_vals ** float(beta), 0.0)
    max_lpow = float(lambda_pow.max())
    C = 0.5 / max_lpow if max_lpow > 1e-18 else 0.5

    for j in range(1, 2 ** n_phase):
        lam_pow = float(lambda_pow[j])
        if lam_pow < 1e-18:
            continue
        ratio = float(C * lam_pow)
        if ratio > 1.0:
            ratio = 1.0
        if ratio < -1.0:
            ratio = -1.0
        theta_j = 2.0 * float(np.arcsin(ratio))
        ry_sub = QuantumCircuit(1, name=f"Ry_{j}")
        ry_sub.ry(theta_j, 0)
        ry_gate = ry_sub.to_gate(label=f"Ry_{j}")
        cry = ry_gate.control(num_ctrl_qubits=n_phase, ctrl_state=j)
        qc.append(cry, list(ph_reg) + [anc[0]])

    qc.append(QFT(n_phase, inverse=False, do_swaps=True), ph_reg)
    for k in reversed(range(n_phase)):
        U_pow_inv = matrix_exp_hermitian(A_scaled, -t * (2 ** k))
        U_gate_inv = UnitaryGate(U_pow_inv, label=f"U^-{2**k}")
        cU_inv = U_gate_inv.control(1)
        qc.append(cU_inv, [ph_reg[k]] + list(b_reg))
    qc.h(ph_reg)

    return qc, float(C)


def qpe_regression_probs(
    H: np.ndarray, n_b: int, n_phase: int, alpha: float, beta: float
) -> Tuple[np.ndarray, float, float]:
    A_scaled, _scale = build_matrix_A(H, n_b, alpha)
    b_amp = amp_from_freq(freq_vector(H), n_b)
    qc, C = build_qpe_regression_circuit(A_scaled, b_amp, n_b, n_phase, T_QPE, beta)

    sv = Statevector(qc)
    p = np.abs(sv.data) ** 2
    dim_b = 2 ** n_b
    dim_ph = 2 ** n_phase
    dim_anc = 2
    mat = p.reshape(dim_anc, dim_ph, dim_b)
    p_post = float(mat[1, 0, :].sum())
    if p_post < 1e-18:
        return np.zeros(dim_b, dtype=np.float64), 0.0, C
    p_b = mat[1, 0, :] / p_post
    return p_b, p_post, C


# =========================
# Readout
# =========================
def bias_39(probs: np.ndarray, n_max: int = N_MAX) -> np.ndarray:
    b = np.zeros(n_max, dtype=np.float64)
    for idx, p in enumerate(probs):
        b[idx % n_max] += float(p)
    s = float(b.sum())
    return b / s if s > 0 else b


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pick_next_combination(probs: np.ndarray, k: int = N_NUMBERS, n_max: int = N_MAX) -> Tuple[int, ...]:
    b = bias_39(probs, n_max)
    order = np.argsort(-b, kind="stable")
    return tuple(sorted(int(o + 1) for o in order[:k]))


# =========================
# Determ. grid-optimizacija (n_phase, α, β)
# =========================
def optimize_hparams(H: np.ndarray):
    f_csv = freq_vector(H)
    s_tot = float(f_csv.sum())
    f_csv_n = f_csv / s_tot if s_tot > 0 else np.ones(N_MAX) / N_MAX
    best = None
    for n_phase in GRID_PHASE:
        for alpha in GRID_ALPHA:
            for beta in GRID_BETA:
                try:
                    p_b, p_post, C = qpe_regression_probs(
                        H, NQ_B, int(n_phase), float(alpha), float(beta)
                    )
                    bi = bias_39(p_b)
                    score = cosine(bi, f_csv_n)
                except Exception:
                    continue
                key = (score, int(n_phase), -float(alpha), float(beta))
                if best is None or key > best[0]:
                    best = (
                        key,
                        dict(
                            n_phase=int(n_phase), alpha=float(alpha), beta=float(beta),
                            score=float(score), p_post=float(p_post), C=float(C),
                        ),
                    )
    return best[1] if best else None


def main() -> int:
    H = load_rows(CSV_PATH)
    if H.shape[0] < 1:
        print("premalo redova")
        return 1

    print("Q27 Kvantna regresija (2/5) — QPE spektralna (A^β·b): CSV:", CSV_PATH)
    print("redova:", H.shape[0], "| seed:", SEED, "| nq_b:", NQ_B, "| t:", round(float(T_QPE), 6))

    best = optimize_hparams(H)
    if best is None:
        print("grid optimizacija nije uspela")
        return 2
    print(
        "BEST hparam:",
        "n_phase=", best["n_phase"],
        "| α (ridge):", best["alpha"],
        "| β (spektralni eksponent):", best["beta"],
        "| C (skaler):", round(float(best["C"]), 6),
        "| P(anc=1, ph=0):", round(float(best["p_post"]), 6),
        "| cos(bias, freq_csv):", round(float(best["score"]), 6),
    )

    A_scaled, _ = build_matrix_A(H, NQ_B, float(best["alpha"]))
    eigs = np.linalg.eigvalsh(A_scaled)
    print("--- A (skalirana) eigenvalue info ---")
    print(
        f"  min|λ|={float(np.min(np.abs(eigs))):.6f}  "
        f"max|λ|={float(np.max(np.abs(eigs))):.6f}  "
        f"cond_number={float(np.max(np.abs(eigs)) / max(np.min(np.abs(eigs)), 1e-12)):.4f}"
    )

    f_csv = freq_vector(H)
    s_tot = float(f_csv.sum())
    f_csv_n = f_csv / s_tot if s_tot > 0 else np.ones(N_MAX) / N_MAX

    print("--- demonstracija spektralnog stepena β (isti n_phase, α) ---")
    for beta_demo in GRID_BETA:
        p_b_d, p_post_d, _ = qpe_regression_probs(
            H, NQ_B, int(best["n_phase"]), float(best["alpha"]), float(beta_demo)
        )
        pred_d = pick_next_combination(p_b_d)
        cos_d = cosine(bias_39(p_b_d), f_csv_n)
        print(f"  β={beta_demo:.2f}  P(post)={p_post_d:.6f}  cos={cos_d:.6f}  NEXT={pred_d}")

    p_b, _, _ = qpe_regression_probs(
        H, NQ_B, int(best["n_phase"]), float(best["alpha"]), float(best["beta"])
    )
    pred = pick_next_combination(p_b)
    print("--- glavna predikcija (A^β·b preko QPE spektralne filtracije) ---")
    print("predikcija NEXT:", pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Q27 Kvantna regresija (2/5) — QPE spektralna (A^β·b): CSV: /data/loto7hh_4600_k31.csv
redova: 4600 | seed: 39 | nq_b: 6 | t: 6.283185
BEST hparam: n_phase= 5 | α (ridge): 0.5 | β (spektralni eksponent): 2.0 | C (skaler): 0.532778 | P(anc=1, ph=0): 0.006034 | cos(bias, freq_csv): 0.993052
--- A (skalirana) eigenvalue info ---
  min|λ|=0.033280  max|λ|=0.500000  cond_number=15.0239
--- demonstracija spektralnog stepena β (isti n_phase, α) ---
  β=0.50  P(post)=0.053225  cos=0.866138  NEXT=(4, 9, 12, 14, 19, 22, 38)
  β=1.00  P(post)=0.023357  cos=0.953414  NEXT=(7, 22, 23, 25, 32, 37, 38)
  β=2.00  P(post)=0.006034  cos=0.993052  NEXT=(7, 22, 23, 25, 32, 37, 38)
--- glavna predikcija (A^β·b preko QPE spektralne filtracije) ---
predikcija NEXT: (7, 22, 23, 25, 32, 37, 38)
"""



"""
Q27_qreg2_QPE.py — tehnika: QPE spektralna regresija.

Koncept:
Polinomna/stepena regresija u spektralnom bazisu Hermitske matrice A:
|ψ_x⟩ ∝ A^β · |ψ_b⟩ (β > 0), realizovana preko QPE + ancilla-kontrolisane
rotacije Ry(2·arcsin(C·λ^β)) + inverzne QPE + post-selekcije.

Kolo (nq_b + n_phase + 1 qubit-a):
  StatePreparation(|b⟩) na b-registar.
  QPE: H^⊗n_phase na ph; controlled-U^(2^k) (U=e^{iAt}); inverzna QFT.
  Controlled Ry na anc po j ∈ ph (ctrl_state=j): Ry(2·arcsin(C·λ_j^β)).
  QPE†: QFT; inverzni controlled-U^(2^k); H^⊗n_phase.
Readout:
  Post-select anc=1 ∧ ph=0, marginala b → bias_39 → TOP-7 = NEXT.

Razlika od Q26 (HHL):
  Q26: Ry(2·arcsin(C/λ))  → A⁻¹·b (inverzna regresija, rešavanje sistema).
  Q27: Ry(2·arcsin(C·λ^β)) → A^β·b (stepena regresija, spektralni emphasis).
Isti kostur (QPE + ancilla + QPE†), drugačija funkcija spektra.

Tehnike:
QPE za eigenvalue procenu Hermitske matrice A.
Ancilla-kontrolisana polinomna spektralna funkcija f(λ) = λ^β.
Post-selekcija anc=1 ∧ ph=0 izvodi projekciju na spektralno-pojačano stanje.
UnitaryGate iz eigendecomposition (kompilacioni korak).
Egzaktni Statevector (bez uzorkovanja).
Deterministička grid-optimizacija (n_phase, α, β).

Prednosti:
Direktna polinomna regresija u eigenbazi (A^β bez klasičnog eigenvalue-decomposition
u runtime-u — kvantni QPE ga radi na hardverskom nivou).
Različiti β daju različite regresione modele (A^0.5 = geometric, A^1 = forward,
A^2 = kvadratna emphasis).
Čisto kvantno: bez iterativnog solver-a, bez klasičnog optimizera.
Ceo CSV (pravilo 10): A i b iz CELOG CSV-a.

Nedostaci:
QPE ima konačnu n_phase-bit preciznost → eigenvalue diskretizovani; greška ≤ 1/2^n_phase.
Post-selekcija P(anc=1, ph=0) tipično mala — simulacija egzaktna, hardver bi trebao amplifikaciju.
Eigendecomposition za UnitaryGate je klasično pre-izračunata (O(N³)) — kompilacioni korak.
mod-39 readout meša stanja (dim 2^nq_b = 64 ≠ 39).
"""



"""
QPE spektralna regresija A^β·b (Quantum Phase Estimation) 
Konstruiše unitar U čiji sopstveni fazni spektar kodira CSV-freq distribuciju. 
QPE meri fazu na nekoliko phase-bit-ova → daje diskretizovanu ocenu dominantne „regresione faze" (očekivanje cos/sin). 
Distinktno od QAE (Q8) koje meri amplitudu, ne fazu.
"""
