# quantum-resilience-stresstest-lab

A defensive **AI + quantum stress-testing lab** for a **cloud software supply chain**. It models an 8-node supply chain as a dependency network, simulates cascading outages, and uses **Qiskit QAOA** (local statevector simulation) to answer two questions a resilience or GRC team cares about:

1. **What is the worst-case 2-node cascading failure?**
2. **Which 2 hardening controls reduce the blast radius the most within a fixed budget (10 units)?**

Both answers are checked against a **classical exact brute-force baseline** over all 28 node pairs.

## The network

| # | Node | Hardening control | Cost | NIST CSF 2.0 | NIST SP 800-160 Vol. 2 Rev. 1 |
|---|------|-------------------|------|--------------|-------------------------------|
| 0 | Identity Provider (IdP / SSO) | Phishing-resistant MFA + conditional access | 8 | PR.IR-01 | Privilege Restriction |
| 1 | CI/CD Build Pipeline | Isolated ephemeral runners + signed provenance | 5 | PR.IR-01 | Segmentation |
| 2 | Artifact & Container Registry | Immutable tags + signature verification on pull | 4 | PR.IR-03 | Substantiated Integrity |
| 3 | Cloud Control Plane | Break-glass accounts + least-privilege IAM | 7 | PR.IR-01 | Coordinated Protection |
| 4 | Immutable Backup & Key Vault | Immutable, offline-replicated backups + restore test | 5 | RC.RP-03, RC.RP-05 | Redundancy |
| 5 | Edge API Gateway (WAF / Ingress) | Multi-region active-active ingress + WAF failover | 4 | PR.IR-04 | Redundancy |
| 6 | DNS & Time Sync (DNS / NTP) | Secondary DNS provider + DNSSEC + redundant NTP | 6 | PR.IR-03 | Diversity |
| 7 | Telemetry & SIEM | Tamper-evident centralized logging | 3 | RC.RP-01 | Analytic Monitoring |

27 weighted directed dependency edges connect the nodes. The cascade simulator is deterministic: it uses a bounded max-path propagation, so dependency cycles cannot inflate the results.

## Files

| File | Purpose |
|------|---------|
| `network_model.py` | Nodes, controls, edges, `simulate_cascade()`, `rank_choke_points()` |
| `qaoa_stress_test.py` | QUBO formulations, QUBO-to-Ising conversion, p=2 QAOA circuit, classical exact baseline |
| `report.py` | Writes `resilience_report.json` and prints the GRC executive report |
| `eval_harness.py` | 7 automated checks, exits 0 only if all pass |
| `resilience_report.json` | Machine-readable GRC output with NIST CSF 2.0 and SP 800-160 Vol. 2 mappings |

## How the quantum part works

- Each problem is an **8-variable QUBO**, with one binary variable per node.
  - (a) maximizes the pairwise blast radius, with a penalty for picking anything other than exactly 2 nodes.
  - (b) maximizes the average blast-radius reduction over the top 5 worst failure scenarios, with penalties for picking anything other than exactly 2 controls and for going over budget.
- The QUBO is normalized by dividing by max(|Q|) and converted to an Ising Hamiltonian.
- The QAOA circuit applies Hadamards, then p=2 layers of a cost unitary (`RZ`, `RZZ`) and a mixer (`RX`).
- The angles are optimized with multi-start COBYLA/Powell (fixed seed 42) on exact `Statevector` expectation values.
- The solution is read out as the **most probable valid pair**: a 2-node pair for (a), and a budget-feasible pair for (b).

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 report.py
python3 eval_harness.py
```

Only `qiskit`, `numpy`, and `scipy` are needed. The deprecated `qiskit-algorithms`, `qiskit-optimization`, and `qiskit-aer` packages are not used.

## Verified results

Tested on macOS (Intel MacBook Air, Python 3.14.5) with Qiskit 2.6.3, NumPy 2.5.5, and SciPy 1.18.1.

- **Choke points:** DNS/NTP ranks #1 (score 0.991) and the IdP ranks #2 (score 0.968).
- **Worst-case 2-node failure:** IDP + DNSNTP, blast radius **400.74**. Classical exact and QAOA agree, with an approximation ratio of 1.0000.
- **Best hardening plan within budget 10:** REGISTRY + DNSNTP, cost **10/10**. Classical exact and QAOA agree, with an approximation ratio of 1.0000. The best plan if budget is ignored, IDP + DNSNTP, costs 14, so the budget constraint really does change the answer.
- **Before vs after hardening:**
  - Worst-case scenario: 400.74 -> 315.70 (**21.2% reduction**)
  - Average of the top 5 scenarios: 377.22 -> 235.79 (**37.5% reduction**)
- **QAOA circuits:** 8 qubits, p=2, depth 83 after decomposition (~46 s for (a), ~39 s for (b), ~85 s total on Intel MacBook Air).
- **eval_harness.py:** **7/7 checks passed.**

## Honest limitations

- With 8 qubits, classical brute force over 28 pairs is instant. This lab shows that QAOA can **reproduce** the exact answer. It does not show a quantum advantage.
- The probability that QAOA puts on the optimal pair is modest: 0.0224 for (a) and 0.0303 for (b). That is still well above the 1/256 = 0.0039 of a uniform distribution. The winning pair is picked from the valid solutions only. For (b), the single most probable bitstring overall is not a 2-control plan.
- This QAOA result depends on the fixed seed. Other seeds did not always converge to the #1 pair.
- The network, impact scores, and control effects are a teaching model, not measurements of a real supply chain.

## References

- NIST CSF 2.0: https://www.nist.gov/cyberframework
- NIST SP 800-160 Vol. 2 Rev. 1, Developing Cyber-Resilient Systems: https://csrc.nist.gov/pubs/sp/800/160/v2/r1/final
- Qiskit: https://www.ibm.com/quantum/qiskit
