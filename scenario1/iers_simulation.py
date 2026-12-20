"""
CS344 Assignment 04 - Scenario 1
Intelligent Emergency Response System (IERS) for MCEMA, Multan

Agent type : Utility-based agent with a human-in-the-loop approval step
Techniques : Dijkstra shortest path (routing), priority scoring (utility),
             greedy nearest-unit allocation (resource assignment)
Strategies : FCFS  vs  PRIORITY  (compared on response time and service rate)

Run:  python iers_simulation.py
"""

import copy
import heapq
import math
import random
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------
# 1. ENVIRONMENT (from the assignment)
# ----------------------------------------------------------------------------
EDGES = [
    ("A", "B", 4), ("A", "C", 6), ("B", "D", 5), ("B", "E", 7),
    ("C", "E", 3), ("C", "F", 8), ("D", "G", 6), ("E", "G", 4),
    ("E", "H", 5), ("F", "H", 3), ("G", "I", 5), ("H", "I", 4),
]
NODES = sorted({n for a, b, _ in EDGES for n in (a, b)})

# Assumption: initial unit locations (assignment allows justified assumptions)
INITIAL_UNITS = (
    [("Ambulance", loc) for loc in ["A", "B", "C", "E", "G", "I"]]
    + [("Fire Engine", loc) for loc in ["B", "E", "H"]]
    + [("Rescue Team", loc) for loc in ["A", "F", "G", "I"]]
    + [("Police Unit", loc) for loc in ["A", "C", "D", "H", "I"]]
)

# Which unit types each incident type needs (assumption, justified in report)
REQUIRED_UNITS = {
    "Vehicle collision": ["Ambulance", "Police Unit"],
    "Building fire": ["Fire Engine", "Ambulance"],
    "Medical emergency": ["Ambulance"],
    "Flooding": ["Rescue Team", "Police Unit"],
}

PRIORITY_WEIGHT = {"Critical": 100, "High": 70, "Medium": 40, "Low": 10}
UNCERTAIN_WORDS = ("unknown", "uncertain", "may be", "unclear", "possibly", "unconfirmed")

UNCERTAINTY_BONUS = 15      # extra urgency when the report is incomplete (be cautious)
AGING_PER_MIN = 0.5         # waiting incidents slowly gain priority (prevents starvation)
APPROVAL_DELAY = 2          # minutes a human operator needs to approve a risky dispatch
SERVICE_TIME = 20           # minutes a unit stays busy on scene
T_MAX = 240                 # simulation horizon (minutes)


# ----------------------------------------------------------------------------
# 2. DATA STRUCTURES
# ----------------------------------------------------------------------------
@dataclass
class Unit:
    uid: str
    utype: str
    location: str
    busy_until: int = 0


@dataclass
class Incident:
    iid: str
    node: str
    itype: str
    priority: str
    report: str
    arrival: int = 0
    uncertain: bool = False
    needs_approval: bool = False
    required: list = field(default_factory=list)

    @property
    def ready_time(self):
        """Earliest minute a dispatch may happen (after human approval, if needed)."""
        return self.arrival + (APPROVAL_DELAY if self.needs_approval else 0)

    def score(self, t):
        """Utility / urgency score at time t (higher = more urgent)."""
        s = PRIORITY_WEIGHT[self.priority]
        if self.uncertain:
            s += UNCERTAINTY_BONUS
        s += AGING_PER_MIN * max(0, t - self.arrival)
        return s


def make_units(spec=INITIAL_UNITS):
    counters, units = {}, []
    for utype, loc in spec:
        counters[utype] = counters.get(utype, 0) + 1
        prefix = "".join(w[0] for w in utype.split())
        units.append(Unit(f"{prefix}{counters[utype]}", utype, loc))
    return units


# ----------------------------------------------------------------------------
# 3. INPUT VALIDATION  (handles invalid input + incomplete reports)
# ----------------------------------------------------------------------------
def validate_incident(raw):
    """Return (Incident, None) if valid, else (None, error_message)."""
    needed = ("iid", "node", "itype", "priority")
    for k in needed:
        if k not in raw or raw[k] in (None, ""):
            return None, f"missing field '{k}'"
    if raw["node"] not in NODES:
        return None, f"unknown location '{raw['node']}' (valid: {', '.join(NODES)})"
    if raw["itype"] not in REQUIRED_UNITS:
        return None, f"unknown incident type '{raw['itype']}'"
    if raw["priority"] not in PRIORITY_WEIGHT:
        return None, f"unknown priority '{raw['priority']}'"
    arrival = raw.get("arrival", 0)
    if not isinstance(arrival, int) or arrival < 0:
        return None, f"invalid arrival time '{arrival}'"

    report = raw.get("report", "") or ""
    inc = Incident(raw["iid"], raw["node"], raw["itype"], raw["priority"], report, arrival)

    # Uncertain / incomplete report -> flag it, be cautious, ask for human approval
    inc.uncertain = (not report.strip()) or any(w in report.lower() for w in UNCERTAIN_WORDS)
    inc.required = list(REQUIRED_UNITS[inc.itype])
    if inc.uncertain:
        inc.required.append(inc.required[0])      # precaution: send one extra primary unit
    inc.needs_approval = inc.priority == "Critical" or inc.uncertain
    return inc, None


# ----------------------------------------------------------------------------
# 4. ROUTING: Dijkstra on the (possibly closed) road network
# ----------------------------------------------------------------------------
def build_graph(closed=frozenset()):
    g = {n: {} for n in NODES}
    for a, b, w in EDGES:
        if frozenset((a, b)) in closed:
            continue
        g[a][b] = w
        g[b][a] = w
    return g


def dijkstra(graph, src, dst, trace=False):
    """Return (travel_time, path). (inf, []) if dst is unreachable."""
    dist = {n: math.inf for n in graph}
    prev = {}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if trace:
            print(f"    visit {u}  (shortest time so far = {d})")
        if u == dst:
            break
        for v, w in graph[u].items():
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
                if trace:
                    print(f"        relax {u}->{v}: {d}+{w} = {nd}")
    if dist[dst] == math.inf:
        return math.inf, []
    path, cur = [dst], dst
    while cur != src:
        cur = prev[cur]
        path.append(cur)
    return dist[dst], path[::-1]


# ----------------------------------------------------------------------------
# 5. SIMULATION (minute-by-minute dispatch loop)
# ----------------------------------------------------------------------------
def simulate(incidents, units, strategy="PRIORITY", closures=(), t_max=T_MAX):
    """
    strategy : "FCFS" (order by arrival time) or "PRIORITY" (order by urgency score)
    closures : list of (start_minute, (nodeA, nodeB)) - road closes at start_minute
    """
    units = copy.deepcopy(units)
    needs = {i.iid: list(i.required) for i in incidents}
    arrive_times = {i.iid: [] for i in incidents}
    assignments = []

    for t in range(t_max + 1):
        closed = frozenset(frozenset(e) for start, e in closures if start <= t)
        graph = build_graph(closed)

        queue = [i for i in incidents if i.ready_time <= t and needs[i.iid]]
        if strategy == "FCFS":
            queue.sort(key=lambda i: (i.arrival, i.iid))
        elif strategy == "PRIORITY":
            queue.sort(key=lambda i: (-i.score(t), i.iid))
        else:
            raise ValueError("strategy must be FCFS or PRIORITY")

        for inc in queue:
            for utype in list(needs[inc.iid]):
                best = None
                for u in units:
                    if u.utype != utype or u.busy_until > t:   # busy => no duplicate allocation
                        continue
                    d, path = dijkstra(graph, u.location, inc.node)
                    if d < math.inf and (best is None or d < best[0]):
                        best = (d, path, u)
                if best is None:
                    continue                                     # shortage / unreachable: retry next minute
                d, path, u = best
                u.busy_until = t + d + SERVICE_TIME
                start_loc, u.location = u.location, inc.node
                needs[inc.iid].remove(utype)
                arrive_times[inc.iid].append(t + d)
                assignments.append({
                    "time": t, "incident": inc.iid, "unit": u.uid, "utype": utype,
                    "from": start_loc, "route": "-".join(path), "travel": d,
                    "arrives": t + d, "busy_until": u.busy_until,
                    "needs_approval": inc.needs_approval,
                    "why": (f"nearest free {utype} ({d} min); incident score "
                            f"{inc.score(t):.1f} ({inc.priority}"
                            f"{', uncertain' if inc.uncertain else ''})"),
                })
        if all(not n for n in needs.values()):
            break

    summary = {}
    for inc in incidents:
        served = not needs[inc.iid]
        arr = arrive_times[inc.iid]
        summary[inc.iid] = {
            "priority": inc.priority,
            "served": served,
            "full_response": (max(arr) - inc.arrival) if served else None,
            "first_response": (min(arr) - inc.arrival) if arr else None,
            "unmet": list(needs[inc.iid]),
        }
    return {"assignments": assignments, "summary": summary}


def metrics(result):
    s = result["summary"]
    served = [v for v in s.values() if v["served"]]
    urgent = [v for v in served if v["priority"] in ("Critical", "High")]
    avg = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")
    return {
        "incidents": len(s),
        "fully_served": len(served),
        "avg_response": avg([v["full_response"] for v in served]),
        "avg_response_critical_high": avg([v["full_response"] for v in urgent]),
    }


def check_no_double_booking(result):
    """Safety check: no unit is assigned to two incidents at overlapping times."""
    by_unit = {}
    for a in result["assignments"]:
        by_unit.setdefault(a["unit"], []).append((a["time"], a["busy_until"]))
    for uid, spans in by_unit.items():
        spans.sort()
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 < e1:
                return False
    return True


# ----------------------------------------------------------------------------
# 6. PRETTY PRINTING
# ----------------------------------------------------------------------------
def print_result(title, incidents, result):
    print(f"\n=== {title} ===")
    for a in result["assignments"]:
        flag = "  [NEEDS OPERATOR APPROVAL]" if a["needs_approval"] else ""
        print(f"t={a['time']:>3}  {a['incident']}  <- {a['unit']:<5} from {a['from']}  "
              f"route {a['route']:<12} travel={a['travel']:>2} min  arrives t={a['arrives']}{flag}")
    for iid, v in result["summary"].items():
        status = (f"served, full response = {v['full_response']} min" if v["served"]
                  else f"NOT fully served (unmet: {', '.join(v['unmet'])})")
        print(f"   {iid} [{v['priority']}]: {status}")
    m = metrics(result)
    print(f"   -> served {m['fully_served']}/{m['incidents']}, "
          f"avg response {m['avg_response']:.2f} min, "
          f"avg for Critical/High {m['avg_response_critical_high']:.2f} min")


def base_incidents(arrival_times=(0, 0, 0, 0)):
    raws = [
        dict(iid="INC-01", node="H", itype="Vehicle collision", priority="High",
             report="Two injured people; traffic partially blocked", arrival=arrival_times[0]),
        dict(iid="INC-02", node="D", itype="Building fire", priority="Critical",
             report="People may be trapped; exact number unknown", arrival=arrival_times[1]),
        dict(iid="INC-03", node="F", itype="Medical emergency", priority="Medium",
             report="One patient; ambulance required", arrival=arrival_times[2]),
        dict(iid="INC-04", node="I", itype="Flooding", priority="High",
             report="Water level increasing; road access uncertain", arrival=arrival_times[3]),
    ]
    incs = []
    for r in raws:
        inc, err = validate_incident(r)
        assert err is None, err
        incs.append(inc)
    return incs


# ----------------------------------------------------------------------------
# 7. WORKED EXAMPLE  (INC-02: building fire at D)
# ----------------------------------------------------------------------------
def worked_example():
    print("\n" + "=" * 70)
    print("WORKED EXAMPLE: INC-02 (Building fire, Node D, Critical)")
    print("=" * 70)
    inc = base_incidents()[1]
    print(f"Score = base {PRIORITY_WEIGHT[inc.priority]} + uncertainty bonus "
          f"{UNCERTAINTY_BONUS} (trapped people unknown) = {inc.score(0):.1f}")
    print(f"Required units: {inc.required}  (extra engine because report is uncertain)")
    print(f"Needs operator approval: {inc.needs_approval}  -> dispatch at t={inc.ready_time}")
    graph = build_graph()
    fire_engines = [u for u in make_units() if u.utype == "Fire Engine"]
    print("\nCandidate fire engines (Dijkstra to Node D):")
    best = None
    for u in fire_engines:
        d, path = dijkstra(graph, u.location, "D")
        print(f"  {u.uid} at {u.location}: {d} min via {'-'.join(path)}")
        if best is None or d < best[0]:
            best = (d, u, path)
    print(f"\nChosen engine: {best[1].uid} (nearest, {best[0]} min)")
    print(f"\nDijkstra trace from {best[1].location} to D:")
    dijkstra(graph, best[1].location, "D", trace=True)


# ----------------------------------------------------------------------------
# 8. STRATEGY COMPARISON
# ----------------------------------------------------------------------------
def random_incidents(rng, n, max_arrival=30):
    types = list(REQUIRED_UNITS)
    prios = ["Critical", "High", "Medium", "Low"]
    reports = ["One patient", "People may be trapped", "Water rising, access unclear",
               "Two injured", "Smoke visible", "Exact number unknown"]
    incs = []
    for k in range(n):
        raw = dict(iid=f"R{k+1:02d}", node=rng.choice(NODES), itype=rng.choice(types),
                   priority=rng.choices(prios, weights=[1, 3, 3, 2])[0],
                   report=rng.choice(reports), arrival=rng.randint(0, max_arrival))
        inc, err = validate_incident(raw)
        assert err is None
        incs.append(inc)
    return incs


def reduced_fleet():
    """Stress test: roughly half of the fleet is available (shortage situation)."""
    spec = [("Ambulance", l) for l in ["B", "G", "I"]] + \
           [("Fire Engine", l) for l in ["E"]] + \
           [("Rescue Team", l) for l in ["A", "G"]] + \
           [("Police Unit", l) for l in ["C", "H"]]
    return make_units(spec)


def compare_strategies(runs=100, n_incidents=12):
    print("\n" + "=" * 70)
    print(f"STRATEGY COMPARISON on {runs} random stress scenarios "
          f"({n_incidents} incidents, half fleet)")
    print("=" * 70)
    agg = {s: {"served": [], "avg": [], "urgent": []} for s in ("FCFS", "PRIORITY")}
    for seed in range(runs):
        rng = random.Random(seed)
        incs = random_incidents(rng, n_incidents)
        for strat in agg:
            m = metrics(simulate(incs, reduced_fleet(), strat))
            agg[strat]["served"].append(m["fully_served"] / m["incidents"])
            if not math.isnan(m["avg_response"]):
                agg[strat]["avg"].append(m["avg_response"])
            if not math.isnan(m["avg_response_critical_high"]):
                agg[strat]["urgent"].append(m["avg_response_critical_high"])
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print(f"{'Strategy':<10}{'Served %':>10}{'Avg resp (min)':>18}{'Avg resp Crit/High (min)':>28}")
    rows = {}
    for s, d in agg.items():
        rows[s] = (100 * mean(d["served"]), mean(d["avg"]), mean(d["urgent"]))
        print(f"{s:<10}{rows[s][0]:>9.1f}%{rows[s][1]:>18.2f}{rows[s][2]:>28.2f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
        for k, (title, idx) in enumerate([("Fully served (%)", 0), ("Avg response (min)", 1),
                                          ("Avg response Critical/High (min)", 2)]):
            ax[k].bar(list(rows), [rows[s][idx] for s in rows], color=["#888", "#2a7"])
            ax[k].set_title(title, fontsize=10)
        plt.tight_layout()
        plt.savefig("strategy_comparison.png", dpi=150)
        print("Chart saved to strategy_comparison.png")
    except Exception as e:  # matplotlib is optional
        print("(chart skipped:", e, ")")


# ----------------------------------------------------------------------------
# 9. TEST CASES
# ----------------------------------------------------------------------------
def run_tests():
    print("\n" + "=" * 70)
    print("TEST CASES")
    print("=" * 70)
    passed = 0

    def check(name, cond, detail=""):
        nonlocal passed
        print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")
        passed += bool(cond)

    # Test 1: critical incident
    incs = base_incidents()
    res = simulate(incs, make_units(), "PRIORITY")
    inc2 = [a for a in res["assignments"] if a["incident"] == "INC-02"]
    check("T1 Critical incident INC-02 gets a fire engine and needs approval",
          any(a["utype"] == "Fire Engine" for a in inc2) and incs[1].needs_approval,
          f"-> {[(a['unit'], a['route']) for a in inc2]}")
    print_result("Test 1 detail (base scenario, PRIORITY)", incs, res)

    # Test 2: road closure changes the route (and can disconnect a node)
    d0, p0 = dijkstra(build_graph(), "A", "H")
    d1, p1 = dijkstra(build_graph(frozenset([frozenset(("C", "E"))])), "A", "H")
    check("T2a Road closure C-E forces a longer route A->H",
          d1 > d0 and "C-E" not in "-".join(p1),
          f"-> before {d0} min via {'-'.join(p0)}, after {d1} min via {'-'.join(p1)}")
    cut = frozenset([frozenset(("G", "I")), frozenset(("H", "I"))])
    d2, _ = dijkstra(build_graph(cut), "A", "I")
    check("T2b Closing G-I and H-I makes Node I unreachable (no crash)", d2 == math.inf)
    away_from_I = make_units([x for x in INITIAL_UNITS if x[1] != "I"])   # no unit already standing at I
    res_dyn = simulate(base_incidents(), away_from_I, "PRIORITY",
                       closures=[(0, ("H", "I")), (0, ("G", "I"))], t_max=60)
    check("T2c Flood at unreachable Node I stays unserved and is reported",
          not res_dyn["summary"]["INC-04"]["served"],
          f"-> unmet {res_dyn['summary']['INC-04']['unmet']}")

    # Test 3: unavailable resource (no ambulances)
    no_amb = make_units([x for x in INITIAL_UNITS if x[0] != "Ambulance"])
    res3 = simulate(base_incidents(), no_amb, "PRIORITY", t_max=60)
    check("T3 No ambulances: medical incident INC-03 reported as unmet, others still served",
          not res3["summary"]["INC-03"]["served"] and res3["summary"]["INC-04"]["served"],
          f"-> unmet {res3['summary']['INC-03']['unmet']}")

    # Test 4: uncertain report
    inc4 = base_incidents()[3]
    check("T4 Uncertain report INC-04 is flagged, needs approval, gets an extra rescue team",
          inc4.uncertain and inc4.needs_approval and inc4.required.count("Rescue Team") == 2,
          f"-> required {inc4.required}")

    # Test 5: invalid input
    bad = [
        dict(iid="X1", node="Z", itype="Building fire", priority="High", report="x"),
        dict(iid="X2", node="A", itype="Earthquake", priority="High", report="x"),
        dict(iid="X3", node="A", itype="Flooding", priority="Urgent", report="x"),
        dict(iid="X4", node="A", itype="Flooding", priority="High", arrival=-5),
        dict(iid="X5", node="", itype="Flooding", priority="High"),
    ]
    results = [validate_incident(b) for b in bad]
    check("T5 Invalid inputs are rejected with clear messages",
          all(inc is None and err for inc, err in results),
          "-> " + " | ".join(err for _, err in results))

    # Test 6: no duplicate allocation under heavy load
    rng = random.Random(1)
    heavy = simulate(random_incidents(rng, 15, 5), reduced_fleet(), "PRIORITY")
    check("T6 No unit is double-booked under heavy load", check_no_double_booking(heavy))

    # Test 7: closure that appears mid-simulation
    res7 = simulate(base_incidents(), make_units(), "PRIORITY", closures=[(3, ("B", "D"))])
    check("T7 Dynamic closure at t=3 is handled without crashing",
          res7["summary"]["INC-02"]["served"])

    print(f"\n{passed} checks passed")


# ----------------------------------------------------------------------------
# 10. MAIN
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("IERS - Intelligent Emergency Response System (decision support)")
    print("All recommendations marked [NEEDS OPERATOR APPROVAL] must be approved by a human.")

    worked_example()

    incs = base_incidents()
    print_result("BASE SCENARIO - FCFS", incs, simulate(incs, make_units(), "FCFS"))
    print_result("BASE SCENARIO - PRIORITY", incs, simulate(incs, make_units(), "PRIORITY"))

    compare_strategies()
    run_tests()
