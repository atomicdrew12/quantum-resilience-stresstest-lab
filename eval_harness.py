"""
eval_harness.py - Automated verification for the resilience stress-test lab.

Prints [PASS] / [FAIL] for each check and exits 0 only if every check passes.
"""

import json
import os
import subprocess
import sys

import network_model as nm
import qaoa_stress_test as qs

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "resilience_report.json")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def main():
    # 1. Network model integrity
    ids = [n["id"] for n in nm.NODES]
    weights_ok = all(0 < w <= 1 for _, _, w in nm.EDGES)
    endpoints_ok = all(0 <= s < 8 and 0 <= t < 8 and s != t for s, t, _ in nm.EDGES)
    run1 = [nm.simulate_cascade(p) for p in nm.all_pairs()]
    run2 = [nm.simulate_cascade(p) for p in nm.all_pairs()]
    check("1. Network model integrity",
          len(nm.NODES) == 8 and ids == list(range(8)) and weights_ok and endpoints_ok and run1 == run2,
          f"8 nodes, {len(nm.EDGES)} edges, weights in (0,1], repeat runs identical={run1 == run2}")

    # 2. Cascade math sanity
    zero_ok = nm.blast_radius(()) == 0
    mono_ok = all(nm.blast_radius(p) >= nm.blast_radius((p[0],)) - 1e-9 and
                  nm.blast_radius(p) >= nm.blast_radius((p[1],)) - 1e-9 for p in nm.all_pairs())
    harden_ok = all(nm.blast_radius(p, h) <= nm.blast_radius(p) + 1e-9
                    for p in nm.all_pairs() for h in nm.all_pairs())
    check("2. Cascade math sanity", zero_ok and mono_ok and harden_ok,
          f"zero failures -> {nm.blast_radius(())}, 2-node >= 1-node monotone={mono_ok}, hardening never increases blast={harden_ok}")

    # 3. Classical exact baseline completeness
    f_table = qs.failure_pair_table()
    _, h_table = qs.hardening_pair_table()
    feasible = [r for r in h_table if r["within_budget"]]
    budget_ok = all((r["cost"] <= qs.BUDGET) == r["within_budget"] for r in h_table) and \
        all(r["cost"] <= qs.BUDGET for r in feasible) and len(feasible) < len(h_table)
    sorted_ok = all(f_table[i]["blast_radius"] >= f_table[i + 1]["blast_radius"] for i in range(len(f_table) - 1))
    check("3. Classical exact baseline completeness",
          len(f_table) == 28 and len(h_table) == 28 and budget_ok and sorted_ok,
          f"{len(f_table)} failure pairs, {len(feasible)} of {len(h_table)} hardening pairs within budget {qs.BUDGET}")

    res = qs.run_stress_test()
    fw, hd = res["worst_case_failure"], res["optimal_hardening"]

    # 4. QAOA worst-case failure recovery
    a_pair = tuple(fw["qaoa"]["pair"])
    check("4. QAOA worst-case failure recovery",
          fw["qaoa"]["matches_classical"] and fw["qaoa"]["approximation_ratio"] >= 0.99 and len(a_pair) == 2,
          f"QAOA {fw['qaoa']['label']} vs classical {fw['classical_exact']['label']}, "
          f"ratio {fw['qaoa']['approximation_ratio']:.4f}, P(optimal) {fw['qaoa']['probability_optimal']:.4f}")

    # 5. QAOA optimal hardening recovery
    b_pair = tuple(hd["qaoa"]["pair"])
    check("5. QAOA optimal hardening recovery",
          hd["qaoa"]["matches_classical"] and hd["qaoa"]["approximation_ratio"] >= 0.99
          and hd["qaoa"]["cost"] <= qs.BUDGET and nm.control_cost(b_pair) <= qs.BUDGET,
          f"QAOA {hd['qaoa']['label']} (cost {hd['qaoa']['cost']}/{qs.BUDGET}) vs classical {hd['classical_exact']['label']}, "
          f"ratio {hd['qaoa']['approximation_ratio']:.4f}, P(optimal) {hd['qaoa']['probability_optimal']:.4f}")

    # 6. Measurable blast-radius reduction
    proc = subprocess.run([sys.executable, os.path.join(HERE, "report.py")], cwd=HERE,
                          capture_output=True, text=True)
    rep = None
    if os.path.exists(REPORT):
        with open(REPORT) as f:
            rep = json.load(f)
    if rep:
        ba = rep["before_after"]
        check("6. Measurable blast-radius reduction",
              ba["worst_case_reduction_pct"] >= 20.0 and ba["top_scenarios_avg_reduction_pct"] >= 20.0,
              f"worst case {ba['worst_case_reduction_pct']:.1f}%, top-scenario average {ba['top_scenarios_avg_reduction_pct']:.1f}%")
    else:
        check("6. Measurable blast-radius reduction", False, "report.py did not produce resilience_report.json")

    # 7. Report schema
    required = ["network", "choke_point_ranking", "worst_case_two_node_failure", "optimal_hardening_plan",
                "before_after", "framework_mappings"]
    ok7, detail = False, "invalid or missing JSON"
    if rep is not None and proc.returncode == 0:
        missing = [k for k in required if k not in rep]
        blob = json.dumps(rep)
        csf_ok = all(c in blob for c in ["PR.IR-01", "PR.IR-03", "PR.IR-04", "RC.RP-01", "RC.RP-03", "RC.RP-05"])
        sp_ok = "800-160" in blob
        rank_ok = len(rep.get("choke_point_ranking", [])) == 8
        ok7 = not missing and csf_ok and sp_ok and rank_ok
        detail = f"sections ok={not missing}, 8 choke points={rank_ok}, CSF 2.0 PR.IR/RC.RP={csf_ok}, SP 800-160 Vol. 2={sp_ok}"
    check("7. resilience_report.json generation & schema", ok7, detail)

    passed = sum(results)
    print("-" * 60)
    print(f"Result: {passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
