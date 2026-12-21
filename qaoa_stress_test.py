"""
qaoa_stress_test.py - QAOA stress test for the Cloud Supply Chain network.

Two defensive optimization problems, each written as an explicit 8-variable QUBO
(one binary variable per node) and solved two ways:

  (a) Worst-case 2-node cascading failure
        maximize  blast_radius({i, j})
        subject to exactly 2 nodes fail
  (b) Optimal 2-control hardening within a fixed budget
        maximize  average blast-radius reduction over the top-K worst failure pairs
        subject to exactly 2 controls and cost(i) + cost(j) <= BUDGET

The quantum solver is the Quantum Approximate Optimization Algorithm (QAOA),
built directly with Qiskit circuits and evaluated exactly (noiseless) with
qiskit.quantum_info.Statevector. The classical baseline is exact brute force over
all C(8, 2) = 28 pairs. Only qiskit, numpy and scipy are required.
"""

import time
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

import network_model as nm

N = nm.N_NODES
BUDGET = 10          # hardening budget units; the unconstrained best pair costs more
TOP_K = 5            # worst-case failure scenarios used to score hardening plans
K_CARD = 2           # exactly two nodes / two controls
QAOA_LAYERS = 2      # p
SEED = 42            # fixed seed for deterministic multi-start optimizer

PAIRS = list(combinations(range(N), 2))


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
def failure_pair_table():
    """Blast radius of every 2-node failure, sorted worst first."""
    rows = [{"pair": p, "label": nm.pair_label(p), "blast_radius": nm.blast_radius(p)} for p in PAIRS]
    rows.sort(key=lambda r: (-r["blast_radius"], r["pair"]))
    return rows


def hardening_pair_table(budget=BUDGET, top_k=TOP_K):
    """Score every 2-control hardening plan against the top-K worst failure pairs."""
    scenarios = [r["pair"] for r in failure_pair_table()[:top_k]]
    base = [nm.blast_radius(s) for s in scenarios]
    rows = []
    for h in PAIRS:
        after = [nm.blast_radius(s, h) for s in scenarios]
        scen_after = [nm.blast_radius(s, h) for s in nm.all_pairs()]
        cost = nm.control_cost(h)
        rows.append({
            "pair": h,
            "label": nm.pair_label(h),
            "cost": cost,
            "within_budget": cost <= budget,
            "avg_reduction": round(sum(b - a for b, a in zip(base, after)) / top_k, 4),
            "top_scenario_before": base,
            "top_scenario_after": after,
            "worst_case_before": base[0],
            "worst_case_after": after[0],
            "worst_case_after_any_pair": max(scen_after),
            "avg_all_pairs_before": round(sum(nm.blast_radius(s) for s in nm.all_pairs()) / len(PAIRS), 4),
            "avg_all_pairs_after": round(sum(scen_after) / len(PAIRS), 4),
        })
    rows.sort(key=lambda r: (-r["avg_reduction"], r["pair"]))
    return scenarios, rows


# ---------------------------------------------------------------------------
# QUBO construction:  E(x) = offset + sum_i Q[i][i] x_i + sum_{i<j} Q[i][j] x_i x_j
# ---------------------------------------------------------------------------
def _add_cardinality_penalty(Q, k, penalty):
    """penalty * (sum_i x_i - k)^2 = penalty * [(1 - 2k) sum x_i + 2 sum_{i<j} x_i x_j + k^2]."""
    for i in range(N):
        Q[i][i] += penalty * (1 - 2 * k)
    for i, j in PAIRS:
        Q[i][j] += 2 * penalty
    return penalty * k * k


def build_failure_qubo(penalty_scale=3.0):
    """(a) Minimize -blast(i,j) for the chosen pair, penalize Hamming weight != 2."""
    table = failure_pair_table()
    scale = max(r["blast_radius"] for r in table)
    Q = np.zeros((N, N))
    for r in table:
        i, j = r["pair"]
        Q[i][j] += -r["blast_radius"] / scale          # maximize blast radius
    offset = _add_cardinality_penalty(Q, K_CARD, penalty_scale)
    return normalize_qubo(Q, offset, scale)


def normalize_qubo(Q, offset, scale):
    """Divide Q and the offset by max(|Q|) so all energies are O(1).

    This keeps the QAOA angles gamma smooth in a small range and lets the
    COBYLA/Powell optimizers converge cleanly. Scaling does not change which
    bitstring is optimal.
    """
    m = float(np.max(np.abs(Q)))
    if m > 0:
        Q = Q / m
        offset = offset / m
    return Q, offset, scale


def build_hardening_qubo(budget=BUDGET, top_k=TOP_K, penalty_scale=1.5, budget_scale=1.5):
    """(b) Minimize -reduction(i,j), penalize Hamming weight != 2 and over-budget pairs."""
    _, rows = hardening_pair_table(budget, top_k)
    scale = max(r["avg_reduction"] for r in rows)
    Q = np.zeros((N, N))
    for r in rows:
        i, j = r["pair"]
        Q[i][j] += -r["avg_reduction"] / scale          # maximize reduction
        if not r["within_budget"]:
            over = (r["cost"] - budget) / budget
            Q[i][j] += budget_scale * (1.0 + over)      # penalize over-budget pairs
    offset = _add_cardinality_penalty(Q, K_CARD, penalty_scale)
    return normalize_qubo(Q, offset, scale)


def qubo_energy(Q, offset, bits):
    x = np.asarray(bits, dtype=float)
    e = offset + float(np.sum(np.diag(Q) * x))
    for i, j in PAIRS:
        e += Q[i][j] * x[i] * x[j]
    return e


def qubo_to_ising(Q, offset):
    """Substitute x_i = (1 - z_i) / 2. Returns ({(i,): h_i}, {(i, j): J_ij}, ising_offset)."""
    h = {i: 0.0 for i in range(N)}
    J = {}
    off = offset
    for i in range(N):
        q = Q[i][i]
        off += q / 2
        h[i] -= q / 2
    for i, j in PAIRS:
        q = Q[i][j]
        if q == 0:
            continue
        off += q / 4
        h[i] -= q / 4
        h[j] -= q / 4
        J[(i, j)] = q / 4
    return h, J, off


def all_energies(Q, offset):
    """Energy of every 8-bit string, index = integer value of the bitstring."""
    idx = np.arange(2 ** N)
    X = ((idx[:, None] >> np.arange(N)[None, :]) & 1).astype(float)
    e = offset + X @ np.diag(Q)
    for i, j in PAIRS:
        e += Q[i][j] * X[:, i] * X[:, j]
    return e


# ---------------------------------------------------------------------------
# QAOA circuit and optimization
# ---------------------------------------------------------------------------
def build_qaoa_circuit(h, J, gammas, betas, measure=False):
    """p-layer QAOA: H^n, then p x [cost unitary exp(-i gamma H_C), mixer exp(-i beta sum X)]."""
    p = len(gammas)
    qc = QuantumCircuit(N, N) if measure else QuantumCircuit(N)
    qc.h(range(N))
    for layer in range(p):
        g = gammas[layer]
        # RZ(theta) = exp(-i theta Z / 2)  ->  theta = 2 gamma h_i
        for i, coeff in h.items():
            if abs(coeff) > 1e-15:
                qc.rz(2 * g * coeff, i)
        # RZZ(theta) = exp(-i theta ZZ / 2) -> theta = 2 gamma J_ij
        for (i, j), coeff in J.items():
            qc.rzz(2 * g * coeff, i, j)
        qc.barrier()
        # RX(theta) = exp(-i theta X / 2)  ->  theta = 2 beta
        for i in range(N):
            qc.rx(2 * betas[layer], i)
        if layer < p - 1:
            qc.barrier()
    if measure:
        qc.measure(range(N), range(N))
    return qc


def _bind(template, params, p):
    values = dict(zip(template.parameters, [float(v) for v in params]))
    return template.assign_parameters(values)


def optimize_qaoa(Q, offset, p=QAOA_LAYERS, seed=SEED):
    """Deterministic multi-start optimization of (gamma, beta) on the exact statevector."""
    h, J, _ = qubo_to_ising(Q, offset)
    energies = all_energies(Q, offset)
    # Parameterized template: parameters ordered [g0..g_{p-1}, b0..b_{p-1}]
    from qiskit.circuit import Parameter
    gp = [Parameter(f"g{l}") for l in range(p)]
    bp = [Parameter(f"b{l}") for l in range(p)]
    template = build_qaoa_circuit(h, J, gp, bp)

    def expectation(params):
        sv = Statevector(_bind(template, params, p))
        return float(np.dot(sv.probabilities(), energies))

    rng = np.random.default_rng(seed)
    starts = [np.concatenate([np.full(p, 0.4), np.full(p, 0.6)]),
              np.concatenate([np.full(p, 1.0), np.full(p, 0.3)])]
    starts += [rng.uniform(0, np.pi, size=2 * p) for _ in range(6)]

    best = None
    n_evals = 0
    for s_i, x0 in enumerate(starts):
        method = "COBYLA" if s_i % 2 == 0 else "Powell"
        res = minimize(expectation, x0, method=method, options={"maxiter": 400})
        n_evals += res.nfev
        if best is None or res.fun < best.fun - 1e-12:
            best = res
    # polish the best point with the other optimizer
    res = minimize(expectation, best.x, method="COBYLA", options={"maxiter": 400})
    n_evals += res.nfev
    if res.fun < best.fun:
        best = res

    gammas = [float(v) for v in best.x[:p]]
    betas = [float(v) for v in best.x[p:]]
    circuit = _bind(template, best.x, p)
    probs = Statevector(circuit).probabilities()
    return {
        "gammas": gammas, "betas": betas, "expectation": float(best.fun),
        "probs": probs, "circuit": circuit, "optimizer_evaluations": int(n_evals),
        "ising": (h, J),
    }


def _bits_of(index):
    # Qiskit bitstrings print qubit N-1 ... qubit 0; we keep arrays indexed by node id.
    return tuple((index >> q) & 1 for q in range(N))


def decode_qaoa(probs, valid_pairs):
    """Most probable valid solution: the 2-node (and budget-feasible) pair with highest probability."""
    pair_probs = {}
    for pr in valid_pairs:
        i, j = pr
        pair_probs[pr] = float(probs[(1 << i) | (1 << j)])
    ranked = sorted(pair_probs, key=lambda pr: (-pair_probs[pr], pr))
    top_index = int(np.argmax(probs))
    top_bits = _bits_of(top_index)
    return {
        "selected_pair": ranked[0],
        "pair_probabilities": pair_probs,
        "ranked_pairs": ranked,
        "most_probable_bitstring": "".join(str(b) for b in reversed(top_bits)),
        "most_probable_hamming_weight": sum(top_bits),
        "probability_mass_valid": float(sum(pair_probs.values())),
    }


def sample_counts(circuit, shots=4096, seed=SEED):
    """Deterministic shot sampling from the final statevector (fixed seed)."""
    counts = Statevector(circuit).sample_counts(shots, qargs=None, seed=seed)
    return {str(k): int(v) for k, v in counts.items()}


# ---------------------------------------------------------------------------
# Full benchmark
# ---------------------------------------------------------------------------
def run_stress_test(budget=BUDGET, top_k=TOP_K, p=QAOA_LAYERS, verbose=False):
    t_all = time.perf_counter()

    # (a) worst-case 2-node failure
    t0 = time.perf_counter()
    f_table = failure_pair_table()
    f_classical = f_table[0]
    t_classic_a = time.perf_counter() - t0
    Qa, offa, _ = build_failure_qubo()
    t0 = time.perf_counter()
    qa = optimize_qaoa(Qa, offa, p)
    da = decode_qaoa(qa["probs"], PAIRS)
    t_qaoa_a = time.perf_counter() - t0
    a_pair = da["selected_pair"]
    a_blast = nm.blast_radius(a_pair)

    # (b) optimal hardening
    t0 = time.perf_counter()
    scenarios, h_table = hardening_pair_table(budget, top_k)
    feasible = [r for r in h_table if r["within_budget"]]
    h_classical = feasible[0]
    unconstrained = h_table[0]
    t_classic_b = time.perf_counter() - t0
    Qb, offb, _ = build_hardening_qubo(budget, top_k)
    t0 = time.perf_counter()
    qb = optimize_qaoa(Qb, offb, p)
    db = decode_qaoa(qb["probs"], [r["pair"] for r in feasible])
    t_qaoa_b = time.perf_counter() - t0
    b_pair = db["selected_pair"]
    b_row = next(r for r in h_table if r["pair"] == b_pair)
    feasible_pairs = [r["pair"] for r in feasible]

    def circuit_stats(q):
        qc = q["circuit"]
        decomposed = qc.decompose(reps=1)
        return {
            "qubits": qc.num_qubits,
            "layers_p": p,
            "depth": qc.depth(),
            "depth_decomposed": decomposed.depth(),
            "gate_counts": {k: int(v) for k, v in decomposed.count_ops().items()},
        }

    result = {
        "settings": {"budget": budget, "top_k_scenarios": top_k, "qaoa_layers_p": p, "seed": SEED,
                     "hardening_cardinality": K_CARD},
        "worst_case_failure": {
            "classical_exact": {"pair": list(f_classical["pair"]), "label": f_classical["label"],
                                "blast_radius": f_classical["blast_radius"],
                                "pairs_evaluated": len(f_table), "runtime_s": t_classic_a},
            "qaoa": {"pair": list(a_pair), "label": nm.pair_label(a_pair), "blast_radius": a_blast,
                     "approximation_ratio": round(a_blast / f_classical["blast_radius"], 6),
                     "probability_optimal": round(da["pair_probabilities"][f_classical["pair"]], 6),
                     "probability_selected": round(da["pair_probabilities"][a_pair], 6),
                     "probability_mass_valid_pairs": round(da["probability_mass_valid"], 6),
                     "most_probable_bitstring": da["most_probable_bitstring"],
                     "most_probable_hamming_weight": da["most_probable_hamming_weight"],
                     "matches_classical": a_pair == f_classical["pair"],
                     "gammas": [round(g, 6) for g in qa["gammas"]],
                     "betas": [round(b, 6) for b in qa["betas"]],
                     "runtime_s": t_qaoa_a, "circuit": circuit_stats(qa)},
            "ranking": [{"pair": list(r["pair"]), "label": r["label"], "blast_radius": r["blast_radius"]}
                        for r in f_table],
        },
        "optimal_hardening": {
            "scenarios": [{"pair": list(s), "label": nm.pair_label(s), "blast_radius": nm.blast_radius(s)}
                          for s in scenarios],
            "unconstrained_best": {"pair": list(unconstrained["pair"]), "label": unconstrained["label"],
                                   "cost": unconstrained["cost"],
                                   "avg_reduction": unconstrained["avg_reduction"],
                                   "within_budget": unconstrained["within_budget"]},
            "classical_exact": {k: (list(v) if k == "pair" else v) for k, v in h_classical.items()
                                if k not in ("top_scenario_before", "top_scenario_after")}
                               | {"pairs_evaluated": len(h_table), "feasible_pairs": len(feasible),
                                  "runtime_s": t_classic_b},
            "qaoa": {"pair": list(b_pair), "label": b_row["label"], "cost": b_row["cost"],
                     "within_budget": b_row["within_budget"],
                     "avg_reduction": b_row["avg_reduction"],
                     "approximation_ratio": round(b_row["avg_reduction"] / h_classical["avg_reduction"], 6)
                                            if h_classical["avg_reduction"] > 0 else 0.0,
                     "probability_optimal": round(db["pair_probabilities"][h_classical["pair"]], 6),
                     "probability_selected": round(db["pair_probabilities"][b_pair], 6),
                     "probability_mass_feasible_pairs": round(db["probability_mass_valid"], 6),
                     "most_probable_bitstring": db["most_probable_bitstring"],
                     "most_probable_hamming_weight": db["most_probable_hamming_weight"],
                     "matches_classical": b_pair == h_classical["pair"],
                     "gammas": [round(g, 6) for g in qb["gammas"]],
                     "betas": [round(b, 6) for b in qb["betas"]],
                     "runtime_s": t_qaoa_b, "circuit": circuit_stats(qb)},
            "ranking": [{k: (list(v) if k == "pair" else v) for k, v in r.items()
                         if k not in ("top_scenario_before", "top_scenario_after")} for r in h_table],
        },
    }
    result["total_runtime_s"] = time.perf_counter() - t_all
    if verbose:
        print(format_comparison(result))
    return result


def format_comparison(res):
    a_c, a_q = res["worst_case_failure"]["classical_exact"], res["worst_case_failure"]["qaoa"]
    b_c, b_q = res["optimal_hardening"]["classical_exact"], res["optimal_hardening"]["qaoa"]
    budget = res["settings"]["budget"]
    L = []
    L.append("=" * 78)
    L.append("QAOA vs CLASSICAL EXACT BASELINE  (8 qubits, one per supply-chain node)")
    L.append("=" * 78)
    hdr = f"{'Problem':<30}{'Solver':<17}{'Solution':<19}{'Value':>10}"
    L.append(hdr)
    L.append("-" * 78)
    L.append(f"{'(a) Worst-case 2-node failure':<30}{'Classical exact':<17}{a_c['label']:<19}{a_c['blast_radius']:>10.2f}")
    L.append(f"{'':<30}{'QAOA p=' + str(a_q['circuit']['layers_p']):<17}{a_q['label']:<19}{a_q['blast_radius']:>10.2f}")
    L.append(f"{'(b) Best 2-control hardening':<30}{'Classical exact':<17}{b_c['label']:<19}{b_c['avg_reduction']:>10.2f}")
    L.append(f"{'    (budget ' + str(budget) + ')':<30}{'QAOA p=' + str(b_q['circuit']['layers_p']):<17}{b_q['label']:<19}{b_q['avg_reduction']:>10.2f}")
    L.append("-" * 78)
    L.append("Value for (a) = blast radius; value for (b) = average blast-radius reduction")
    L.append(f"over the top {res['settings']['top_k_scenarios']} worst-case failure scenarios.")
    L.append("")
    L.append(f"{'Metric':<40}{'(a) Failure':>18}{'(b) Hardening':>18}")
    L.append("-" * 78)
    rows = [
        ("Recovered classical #1 solution", str(a_q["matches_classical"]), str(b_q["matches_classical"])),
        ("Approximation ratio", f"{a_q['approximation_ratio']:.4f}", f"{b_q['approximation_ratio']:.4f}"),
        ("Probability of optimal pair", f"{a_q['probability_optimal']:.4f}", f"{b_q['probability_optimal']:.4f}"),
        ("Prob. mass on valid solutions", f"{a_q['probability_mass_valid_pairs']:.4f}",
         f"{b_q['probability_mass_feasible_pairs']:.4f}"),
        ("Most probable bitstring (q7..q0)", a_q["most_probable_bitstring"], b_q["most_probable_bitstring"]),
        ("Circuit qubits", str(a_q["circuit"]["qubits"]), str(b_q["circuit"]["qubits"])),
        ("Circuit depth (decomposed)", str(a_q["circuit"]["depth_decomposed"]), str(b_q["circuit"]["depth_decomposed"])),
        ("QAOA runtime (s)", f"{a_q['runtime_s']:.2f}", f"{b_q['runtime_s']:.2f}"),
        ("Classical exact runtime (s)", f"{a_c['runtime_s']:.4f}", f"{b_c['runtime_s']:.4f}"),
    ]
    for name, x, y in rows:
        L.append(f"{name:<40}{x:>18}{y:>18}")
    L.append("-" * 78)
    L.append(f"Total stress-test runtime: {res['total_runtime_s']:.2f} s")
    return "\n".join(L)


if __name__ == "__main__":
    run_stress_test(verbose=True)
