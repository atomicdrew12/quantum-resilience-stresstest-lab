"""
report.py - GRC-style resilience report for the Cloud Supply Chain stress-test lab.

Runs the network model, the QAOA stress test, and the classical exact baselines,
writes resilience_report.json, and prints an executive summary.
"""

import json
import platform
import sys
from datetime import datetime, timezone

import numpy
import qiskit
import scipy

import network_model as nm
import qaoa_stress_test as qs

REPORT_FILE = "resilience_report.json"

CSF_NAMES = {
    "PR.IR-01": "Networks and environments are protected from unauthorized logical access and usage",
    "PR.IR-03": "Mechanisms are implemented to achieve resilience requirements in normal and adverse situations",
    "PR.IR-04": "Adequate resource capacity to ensure availability is maintained",
    "RC.RP-01": "The recovery portion of the incident response plan is executed once initiated",
    "RC.RP-03": "The integrity of backups and other restoration assets is verified before use",
    "RC.RP-05": "The integrity of restored assets is verified, systems and services are restored, and normal operating status is confirmed",
}


def pct(before, after):
    return round(100.0 * (before - after) / before, 2) if before else 0.0


def build_report():
    choke = nm.rank_choke_points()
    res = qs.run_stress_test()
    budget = res["settings"]["budget"]

    fw = res["worst_case_failure"]
    worst_pair = tuple(fw["classical_exact"]["pair"])
    worst_sim = nm.simulate_cascade(worst_pair)

    hd = res["optimal_hardening"]
    plan = tuple(hd["qaoa"]["pair"])
    plan_row = next(r for r in hd["ranking"] if tuple(r["pair"]) == plan)
    scenarios = [tuple(s["pair"]) for s in hd["scenarios"]]
    before = [nm.blast_radius(s) for s in scenarios]
    after = [nm.blast_radius(s, plan) for s in scenarios]
    avg_before = sum(before) / len(before)
    avg_after = sum(after) / len(after)
    worst_after_any = max(nm.blast_radius(p, plan) for p in nm.all_pairs())
    worst_after_pair = max(nm.all_pairs(), key=lambda p: nm.blast_radius(p, plan))

    controls = []
    for i in plan:
        c = nm.NODES[i]["control"]
        csf = [c["nist_csf"]] + ([c["nist_csf_also"]] if "nist_csf_also" in c else [])
        controls.append({
            "node": nm.NODES[i]["short_name"],
            "node_name": nm.NODES[i]["name"],
            "control_name": c["control_name"],
            "control_cost": c["control_cost"],
            "nist_csf_2_0": csf,
            "nist_sp_800_160_v2_r1_technique": c["nist_800_160_v2"],
        })

    report = {
        "report_title": "Cloud Supply Chain Resilience Stress-Test Report",
        "scenario": "Cloud Supply Chain",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "qiskit": qiskit.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
        "network": {
            "node_count": nm.N_NODES,
            "edge_count": len(nm.EDGES),
            "nodes": [{
                "id": n["id"], "short_name": n["short_name"], "name": n["name"], "role": n["role"],
                "base_impact": n["base_impact"],
                "control_name": n["control"]["control_name"],
                "control_cost": n["control"]["control_cost"],
                "nist_csf_2_0": [n["control"]["nist_csf"]] + ([n["control"]["nist_csf_also"]] if "nist_csf_also" in n["control"] else []),
                "nist_sp_800_160_v2_r1_technique": n["control"]["nist_800_160_v2"],
            } for n in nm.NODES],
            "edges": [{"source": nm.SHORT[s], "target": nm.SHORT[t], "weight": w} for s, t, w in nm.EDGES],
        },
        "choke_point_ranking": choke,
        "worst_case_two_node_failure": {
            "classical_exact": fw["classical_exact"],
            "qaoa": fw["qaoa"],
            "simulation": worst_sim,
            "top_pairs": fw["ranking"][:5],
            "pairs_evaluated": len(fw["ranking"]),
        },
        "optimal_hardening_plan": {
            "budget": budget,
            "controls_selected": K_COUNT,
            "classical_exact": hd["classical_exact"],
            "qaoa": hd["qaoa"],
            "unconstrained_best": hd["unconstrained_best"],
            "budget_constraint_binding": not hd["unconstrained_best"]["within_budget"],
            "controls": controls,
            "scenarios_evaluated": hd["scenarios"],
        },
        "before_after": {
            "hardening_plan": nm.pair_label(plan),
            "plan_cost": nm.control_cost(plan),
            "budget": budget,
            "worst_case_scenario": nm.pair_label(worst_pair),
            "worst_case_blast_radius_before": round(before[0], 4),
            "worst_case_blast_radius_after": round(after[0], 4),
            "worst_case_reduction_pct": pct(before[0], after[0]),
            "top_scenarios_avg_before": round(avg_before, 4),
            "top_scenarios_avg_after": round(avg_after, 4),
            "top_scenarios_avg_reduction_pct": pct(avg_before, avg_after),
            "worst_case_any_pair_after_hardening": round(worst_after_any, 4),
            "worst_pair_after_hardening": nm.pair_label(worst_after_pair),
            "residual_risk_reduction_pct": pct(before[0], worst_after_any),
            "per_scenario": [{
                "scenario": nm.pair_label(s), "before": round(b, 4), "after": round(a, 4),
                "reduction_pct": pct(b, a),
            } for s, b, a in zip(scenarios, before, after)],
        },
        "framework_mappings": {
            "nist_csf_2_0": {k: CSF_NAMES[k] for k in CSF_NAMES},
            "nist_sp_800_160_v2": "NIST SP 800-160 Vol. 2 Rev. 1, Developing Cyber-Resilient Systems",
            "techniques_used": sorted({n["control"]["nist_800_160_v2"] for n in nm.NODES}),
        },
        "runtime_s": round(res["total_runtime_s"], 3),
    }
    return report


K_COUNT = qs.K_CARD


def print_report(rep):
    L = []
    bar = "=" * 78
    L.append(bar)
    L.append("CLOUD SUPPLY CHAIN RESILIENCE STRESS-TEST  -  GRC EXECUTIVE REPORT")
    L.append(bar)
    env = rep["environment"]
    L.append(f"Python {env['python']} | Qiskit {env['qiskit']} | NumPy {env['numpy']} | SciPy {env['scipy']}")
    L.append(f"Network: {rep['network']['node_count']} nodes, {rep['network']['edge_count']} dependency edges")
    L.append("")
    L.append("1) CHOKE POINT RANKING (solo failure blast radius + dependency centrality)")
    L.append(f"   {'Rank':<5}{'Node':<10}{'Name':<40}{'Solo blast':>11}{'Score':>8}")
    for r in rep["choke_point_ranking"]:
        L.append(f"   {r['rank']:<5}{r['short_name']:<10}{r['name'][:39]:<40}{r['solo_blast_radius']:>11.2f}{r['choke_score']:>8.3f}")
    L.append("")
    fw = rep["worst_case_two_node_failure"]
    L.append("2) WORST-CASE 2-NODE CASCADING FAILURE")
    L.append(f"   Classical exact : {fw['classical_exact']['label']:<20} blast radius {fw['classical_exact']['blast_radius']:.2f}"
             f"  ({fw['pairs_evaluated']} pairs evaluated)")
    L.append(f"   QAOA (p={fw['qaoa']['circuit']['layers_p']})       : {fw['qaoa']['label']:<20} blast radius {fw['qaoa']['blast_radius']:.2f}"
             f"  match={fw['qaoa']['matches_classical']}  approx ratio={fw['qaoa']['approximation_ratio']:.4f}")
    sim = fw["simulation"]
    L.append(f"   Cascade depth {sim['cascade_depth']}, affected nodes ({len(sim['affected_nodes'])}): {', '.join(sim['affected_nodes'])}")
    L.append("")
    hp = rep["optimal_hardening_plan"]
    L.append(f"3) OPTIMAL 2-CONTROL HARDENING PLAN (budget {hp['budget']} units)")
    ub = hp["unconstrained_best"]
    L.append(f"   Best ignoring budget: {ub['label']} (cost {ub['cost']}) -> "
             f"{'over budget, excluded' if not ub['within_budget'] else 'within budget'}")
    L.append(f"   Classical exact : {hp['classical_exact']['label']:<20} cost {hp['classical_exact']['cost']}"
             f"  avg reduction {hp['classical_exact']['avg_reduction']:.2f}"
             f"  ({hp['classical_exact']['feasible_pairs']} budget-feasible pairs)")
    L.append(f"   QAOA (p={hp['qaoa']['circuit']['layers_p']})       : {hp['qaoa']['label']:<20} cost {hp['qaoa']['cost']}"
             f"  avg reduction {hp['qaoa']['avg_reduction']:.2f}"
             f"  match={hp['qaoa']['matches_classical']}  approx ratio={hp['qaoa']['approximation_ratio']:.4f}")
    for c in hp["controls"]:
        L.append(f"     - {c['node']}: {c['control_name']} (cost {c['control_cost']})")
    L.append("")
    ba = rep["before_after"]
    L.append("4) BEFORE vs AFTER HARDENING")
    L.append(f"   Plan: {ba['hardening_plan']}  (cost {ba['plan_cost']} of budget {ba['budget']})")
    L.append(f"   Worst-case scenario {ba['worst_case_scenario']}: {ba['worst_case_blast_radius_before']:.2f} -> "
             f"{ba['worst_case_blast_radius_after']:.2f}  ({ba['worst_case_reduction_pct']:.1f}% reduction)")
    L.append(f"   Average of top {len(ba['per_scenario'])} scenarios: {ba['top_scenarios_avg_before']:.2f} -> "
             f"{ba['top_scenarios_avg_after']:.2f}  ({ba['top_scenarios_avg_reduction_pct']:.1f}% reduction)")
    L.append(f"   Worst remaining 2-node failure after hardening: {ba['worst_pair_after_hardening']} = "
             f"{ba['worst_case_any_pair_after_hardening']:.2f}  ({ba['residual_risk_reduction_pct']:.1f}% below original worst case)")
    L.append(f"   {'Scenario':<22}{'Before':>10}{'After':>10}{'Reduction':>12}")
    for r in ba["per_scenario"]:
        L.append(f"   {r['scenario']:<22}{r['before']:>10.2f}{r['after']:>10.2f}{r['reduction_pct']:>11.1f}%")
    L.append("")
    L.append("5) CONTROL MAPPING (NIST CSF 2.0 / NIST SP 800-160 Vol. 2 Rev. 1)")
    for n in rep["network"]["nodes"]:
        L.append(f"   {n['short_name']:<10}{', '.join(n['nist_csf_2_0']):<20}{n['nist_sp_800_160_v2_r1_technique']:<24}{n['control_name']}")
    L.append("")
    L.append(qs.format_comparison(qs_cache[0]))
    L.append("")
    L.append(f"Report written to {REPORT_FILE}")
    print("\n".join(L))


qs_cache = []


def main():
    # run_stress_test is executed once inside build_report; capture it for the comparison table
    orig = qs.run_stress_test

    def cached(*a, **k):
        r = orig(*a, **k)
        qs_cache.append(r)
        return r

    qs.run_stress_test = cached
    rep = build_report()
    with open(REPORT_FILE, "w") as f:
        json.dump(rep, f, indent=2)
    print_report(rep)


if __name__ == "__main__":
    main()
