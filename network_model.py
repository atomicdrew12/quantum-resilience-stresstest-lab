"""
network_model.py - Cloud Supply Chain critical-infrastructure dependency model.

Defensive resilience modeling only: an 8-node model of a cloud software supply
chain, weighted dependency edges, and a deterministic failure-cascade simulator.
No randomness is used anywhere, so every run gives identical results.

Edge convention: (source, target, weight) means "target depends on source", so a
failure or degradation in *source* cascades downstream into *target*.
"""

from itertools import combinations

N_NODES = 8

# Cascade tuning (fixed constants -> deterministic results)
MAX_HOPS = 6            # bounded propagation depth (also makes cycles safe)
AFFECTED_THRESHOLD = 0.05  # a node counts as "affected" at >= 5% degradation
PROP_BASE = 0.85        # share of a node's degradation passed on per hop

NODES = [
    dict(id=0, short_name="IDP", name="Identity Provider (IdP / SSO)",
         role="Authenticates developers, pipelines, and admins across the supply chain",
         base_impact=85,
         control=dict(control_name="Phishing-resistant MFA + conditional access for IdP/SSO",
                      control_cost=8, self_protection=0.60, containment=0.30,
                      nist_csf="PR.IR-01", nist_800_160_v2="Privilege Restriction")),
    dict(id=1, short_name="CICD", name="CI/CD Build Pipeline (Build & Artifact Signer)",
         role="Builds, tests, and signs release artifacts",
         base_impact=75,
         control=dict(control_name="Isolated ephemeral runners + signed provenance (SLSA-style)",
                      control_cost=5, self_protection=0.55, containment=0.30,
                      nist_csf="PR.IR-01", nist_800_160_v2="Segmentation")),
    dict(id=2, short_name="REGISTRY", name="Artifact & Container Registry",
         role="Stores signed build artifacts and container images for deployment",
         base_impact=70,
         control=dict(control_name="Immutable tags + signature verification on pull",
                      control_cost=4, self_protection=0.70, containment=0.25,
                      nist_csf="PR.IR-03", nist_800_160_v2="Substantiated Integrity")),
    dict(id=3, short_name="CONTROL", name="Cloud Control Plane (Production IAM / Orchestrator)",
         role="Deploys and orchestrates production workloads and IAM policy",
         base_impact=95,
         control=dict(control_name="Break-glass accounts + least-privilege IAM + config drift guard",
                      control_cost=7, self_protection=0.50, containment=0.25,
                      nist_csf="PR.IR-01", nist_800_160_v2="Coordinated Protection")),
    dict(id=4, short_name="VAULT", name="Immutable Backup & Key Vault",
         role="Holds signing keys, secrets, and immutable backups for recovery",
         base_impact=80,
         control=dict(control_name="Immutable, offline-replicated backups + key escrow restore test",
                      control_cost=5, self_protection=0.70, containment=0.20,
                      nist_csf="RC.RP-03", nist_csf_also="RC.RP-05", nist_800_160_v2="Redundancy")),
    dict(id=5, short_name="EDGE", name="Edge API Gateway (WAF / Ingress)",
         role="Customer-facing ingress, WAF filtering, and API routing",
         base_impact=80,
         control=dict(control_name="Multi-region active-active ingress + WAF failover",
                      control_cost=4, self_protection=0.50, containment=0.20,
                      nist_csf="PR.IR-04", nist_800_160_v2="Redundancy")),
    dict(id=6, short_name="DNSNTP", name="DNS & Time Sync (DNS / NTP)",
         role="Name resolution and time synchronization for TLS, tokens, and logs",
         base_impact=65,
         control=dict(control_name="Secondary DNS provider + DNSSEC + redundant authenticated NTP",
                      control_cost=6, self_protection=0.60, containment=0.25,
                      nist_csf="PR.IR-03", nist_800_160_v2="Diversity")),
    dict(id=7, short_name="SIEM", name="Telemetry & SIEM (Logging / Detection)",
         role="Collects logs and detects supply-chain compromise",
         base_impact=50,
         control=dict(control_name="Tamper-evident centralized logging + detection health alerts",
                      control_cost=3, self_protection=0.50, containment=0.15,
                      nist_csf="RC.RP-01", nist_800_160_v2="Analytic Monitoring")),
]

# (source, target, weight): failure in source cascades to target.
EDGES = [
    (0, 1, 0.70),  # IdP -> CI/CD (pipeline service identities)
    (0, 2, 0.50),  # IdP -> Registry (push/pull auth)
    (0, 3, 0.80),  # IdP -> Control Plane (admin SSO)
    (0, 4, 0.60),  # IdP -> Backup Vault (vault access)
    (0, 5, 0.40),  # IdP -> Edge (token validation)
    (0, 7, 0.30),  # IdP -> SIEM (analyst access)
    (1, 2, 0.90),  # CI/CD -> Registry (publishes artifacts)
    (1, 4, 0.30),  # CI/CD -> Vault (signing key use)
    (2, 3, 0.85),  # Registry -> Control Plane (deployments pull images)
    (2, 5, 0.50),  # Registry -> Edge (gateway images)
    (3, 2, 0.30),  # Control Plane -> Registry (hosts registry)  [cycle 2<->3]
    (3, 4, 0.40),  # Control Plane -> Vault
    (3, 5, 0.70),  # Control Plane -> Edge (routing/config)
    (3, 7, 0.40),  # Control Plane -> SIEM (log shipping agents)
    (4, 1, 0.50),  # Vault -> CI/CD (signing keys)               [cycle 1->4->1]
    (4, 3, 0.60),  # Vault -> Control Plane (secrets, restore)   [cycle 3<->4]
    (5, 3, 0.30),  # Edge -> Control Plane (API ingress path)    [cycle 3<->5]
    (5, 7, 0.30),  # Edge -> SIEM (edge logs)
    (6, 0, 0.60),  # DNS/NTP -> IdP
    (6, 1, 0.40),  # DNS/NTP -> CI/CD
    (6, 2, 0.50),  # DNS/NTP -> Registry
    (6, 3, 0.60),  # DNS/NTP -> Control Plane
    (6, 4, 0.40),  # DNS/NTP -> Vault
    (6, 5, 0.70),  # DNS/NTP -> Edge
    (6, 7, 0.50),  # DNS/NTP -> SIEM
    (7, 1, 0.20),  # SIEM -> CI/CD (undetected tampering lingers)
    (7, 3, 0.20),  # SIEM -> Control Plane
]

SHORT = [n["short_name"] for n in NODES]


def node_label(i):
    """Human-readable label such as 'IDP (Identity Provider (IdP / SSO))'."""
    return f"{NODES[i]['short_name']} ({NODES[i]['name']})"


def pair_label(pair):
    return " + ".join(NODES[i]["short_name"] for i in sorted(pair))


def control_cost(nodes_to_harden):
    return sum(NODES[i]["control"]["control_cost"] for i in nodes_to_harden)


def simulate_cascade(failed_nodes, hardened_nodes=None):
    """Deterministically propagate an outage through the dependency graph.

    Model (all values are degradation levels between 0 and 1):
      * Each initially failed node starts at 1.0, or at 1 - self_protection if
        that node is hardened (the control absorbs part of the failure).
      * A node u degraded to level d passes d * weight * PROP to each node that
        depends on it, where PROP = PROP_BASE, reduced by the node's containment factor if u is hardened.
      * A hardened node also absorbs part of any degradation arriving from
        upstream: incoming degradation is multiplied by 1 - self_protection.
      * A node keeps the largest degradation that reaches it (max-path rule),
        so cycles cannot inflate values and propagation stops after MAX_HOPS.
      * Blast radius = sum over nodes of degradation * base_impact.
    """
    failed = sorted(set(int(i) for i in failed_nodes))
    hardened = sorted(set(int(i) for i in (hardened_nodes or [])))
    for i in failed + hardened:
        if not 0 <= i < N_NODES:
            raise ValueError(f"node id {i} out of range")

    level = [0.0] * N_NODES
    depth = [None] * N_NODES
    for f in failed:
        prot = NODES[f]["control"]["self_protection"] if f in hardened else 0.0
        level[f] = 1.0 - prot
        depth[f] = 0

    frontier = list(failed)
    hops = 0
    while frontier and hops < MAX_HOPS:
        hops += 1
        updates = {}
        for (s, t, w) in EDGES:
            if s not in frontier:
                continue
            prop = PROP_BASE * (1.0 - NODES[s]["control"]["containment"]) if s in hardened else PROP_BASE
            cand = level[s] * w * prop
            if t in hardened:
                cand *= 1.0 - NODES[t]["control"]["self_protection"]
            if cand > level[t] + 1e-12 and cand > updates.get(t, 0.0):
                updates[t] = cand
        for t, v in updates.items():
            level[t] = v
            depth[t] = hops
        frontier = sorted(updates)

    node_impacts = {SHORT[i]: round(level[i] * NODES[i]["base_impact"], 4) for i in range(N_NODES)}
    affected = [SHORT[i] for i in range(N_NODES) if level[i] >= AFFECTED_THRESHOLD]
    reached = [depth[i] for i in range(N_NODES) if depth[i] is not None and level[i] >= AFFECTED_THRESHOLD]
    return {
        "failed_nodes": [SHORT[i] for i in failed],
        "hardened_nodes": [SHORT[i] for i in hardened],
        "node_impacts": node_impacts,
        "node_degradation": {SHORT[i]: round(level[i], 6) for i in range(N_NODES)},
        "affected_nodes": affected,
        "total_blast_radius": round(sum(level[i] * NODES[i]["base_impact"] for i in range(N_NODES)), 4),
        "cascade_depth": max(reached) if reached else 0,
    }


def blast_radius(failed_nodes, hardened_nodes=None):
    return simulate_cascade(failed_nodes, hardened_nodes)["total_blast_radius"]


def all_pairs():
    return list(combinations(range(N_NODES), 2))


def pairwise_blast_matrix(hardened_nodes=None):
    """8x8 symmetric matrix M with M[i][j] = blast radius of failing nodes i and j."""
    m = [[0.0] * N_NODES for _ in range(N_NODES)]
    for i, j in all_pairs():
        b = blast_radius((i, j), hardened_nodes)
        m[i][j] = m[j][i] = b
    return m


def weighted_degree(i):
    out_w = sum(w for (s, t, w) in EDGES if s == i)
    in_w = sum(w for (s, t, w) in EDGES if t == i)
    return out_w, in_w


def rank_choke_points():
    """Rank nodes by solo blast radius and dependency centrality.

    choke_score = 0.7 * (solo blast / max solo blast) + 0.3 * (out-weight / max out-weight)
    """
    rows = []
    solo = [blast_radius((i,)) for i in range(N_NODES)]
    outs = [weighted_degree(i)[0] for i in range(N_NODES)]
    for i in range(N_NODES):
        out_w, in_w = weighted_degree(i)
        score = 0.7 * solo[i] / max(solo) + 0.3 * (out_w / max(outs) if max(outs) else 0)
        res = simulate_cascade((i,))
        rows.append({
            "id": i, "short_name": SHORT[i], "name": NODES[i]["name"],
            "solo_blast_radius": solo[i],
            "affected_count": len(res["affected_nodes"]),
            "cascade_depth": res["cascade_depth"],
            "weighted_out_degree": round(out_w, 3),
            "weighted_in_degree": round(in_w, 3),
            "choke_score": round(score, 4),
        })
    rows.sort(key=lambda r: (-r["choke_score"], r["id"]))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return rows


if __name__ == "__main__":
    print("Cloud Supply Chain network: 8 nodes,", len(EDGES), "dependency edges")
    print(f"{'Rank':<5}{'Node':<10}{'Solo blast':>11}{'Affected':>10}{'Out-wt':>8}{'Score':>8}")
    for r in rank_choke_points():
        print(f"{r['rank']:<5}{r['short_name']:<10}{r['solo_blast_radius']:>11.2f}"
              f"{r['affected_count']:>10}{r['weighted_out_degree']:>8.2f}{r['choke_score']:>8.3f}")
    print("\nAll 2-node failures, by blast radius:")
    pairs = sorted(all_pairs(), key=lambda p: -blast_radius(p))
    for p in pairs:
        print(f"  {pair_label(p):<20}{blast_radius(p):>9.2f}")
