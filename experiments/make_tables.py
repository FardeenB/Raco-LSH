"""Tables and in-text numbers of the paper, from results/*.json, written to paper/numbers.md
(and printed), so that every number in the text can be traced back to a results file.

Refuses to run when the results files were made under different bootstrap protocols, and warns
about files without provenance ("_meta", written by experiments/common.py).

usage: python experiments/make_tables.py
"""
import json, math, os, sys

from common import ROOT, DATA, load_products
from lshdd.data import gold_pairs
import run_external

RES = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
OUT = os.path.join(ROOT, "paper", "numbers.md")
metas = {}
# results files whose numbers are compared with each other in the paper
BOOTSTRAPPED = ("blocking.json", "matching.json", "msm.json", "checks.json")
# ... of which these must also use the same number of bootstraps (checks.json only times a few)
SAME_N_BOOT = ("blocking.json", "matching.json", "msm.json")
lines = []


def emit(s=""):
    lines.append(s)


def table(header, body):
    emit("| " + " | ".join(header) + " |")
    emit("|" + "|".join("---" for _ in header) + "|")
    for row in body:
        emit("| " + " | ".join(row) + " |")
    emit()


def load(name):
    with open(os.path.join(RES, name)) as f:
        res = json.load(f)
    metas[name] = res.pop("_meta", None)
    return res


def check_provenance():
    """All bootstrapped results must share split scheme and split seed."""
    for n in BOOTSTRAPPED:
        load(n)
    legacy = [n for n in BOOTSTRAPPED if metas[n] is None]
    if legacy:
        print("WARNING: no provenance in %s; re-run these experiments before using their numbers." % ", ".join(legacy))
    protocols = {n: (metas[n]["split"], metas[n]["split_seed"]) for n in BOOTSTRAPPED if metas[n]}
    if len(set(protocols.values())) > 1:
        raise SystemExit("results files use different bootstrap protocols: %s" % ", ".join(
            "%s: split=%s seed=%s" % (n, s, sd) for n, (s, sd) in sorted(protocols.items())))
    counts = {n: metas[n]["n_boot"] for n in SAME_N_BOOT if n in protocols}
    if len(set(counts.values())) > 1:
        raise SystemExit("results files use different numbers of bootstraps: %s" % ", ".join(
            "%s: %s" % kv for kv in sorted(counts.items())))


def rows(res, prefix, k1_only=False):
    return [dict(v, key=k) for k, v in res.items()
            if k.startswith(prefix) and v["frac"] > 0 and (not k1_only or k.endswith("|k1"))]


def best_f1star(rs):
    return max(rs, key=lambda r: r["F1star"])


def cheapest(rs, pc):
    """Fraction of comparisons at which the PC curve reaches `pc`: log-linear interpolation
    between neighbouring configurations on the (fraction, PC) frontier, so that a coarse
    parameter grid does not penalise a method. Returns the fraction, or None if not reached."""
    front, best = [], -1.0
    for r in sorted(rs, key=lambda r: (r["frac"], -r["PC"])):
        if r["PC"] > best + 1e-12:
            front.append(r); best = r["PC"]
    for i, r in enumerate(front):
        if r["PC"] >= pc:
            if i == 0:
                return r["frac"]
            a = front[i - 1]
            t = (pc - a["PC"]) / (r["PC"] - a["PC"])
            return math.exp(math.log(a["frac"]) + t * (math.log(r["frac"]) - math.log(a["frac"])))
    return None


def pct(x, d=2):
    """A fraction as a percentage with d decimals; '–' for None."""
    return "–" if x is None else ("%." + str(d) + "f") % (100 * x)


def f3(x):
    return "%.3f" % x


def data_sets():
    P = load_products(DATA)
    gold = gold_pairs(P)
    n = len(P)
    within = sum(P[i]["shop"] == P[j]["shop"] for i, j in gold)
    emit("## Data sets (Sect. 4.1, Appendix C.3)")
    emit()
    emit("- TV offers: %d from %d shops, %d model IDs" % (n, len({p["shop"] for p in P}), len({p["gold"] for p in P})))
    emit("- Duplicate pairs: %d (%s%% of all pairs; %d within-shop)" % (len(gold), pct(len(gold) / (n * (n - 1) / 2), 3), within))
    emit("- Bootstraps: %d" % metas["matching.json"]["n_boot"])
    for name in run_external.SETS:
        prods, g = run_external.load(name)
        emit("- %s: %d offers, %d gold pairs" % (name, len(prods), len(g)))
    emit()


def blocking():
    """Table 4 and the candidate-generation numbers of Sect. 4.2 / Appendix C.2."""
    b = load("blocking.json")
    variants = [
        ("MSMP", "msmp|"), ("MSMP+", "msmp_plus|"), ("RaCo-LSH (γ = 2)", "ours|r3|"),
        ("Unweighted", "ours_gamma0_unweighted|r3|"), ("γ = 1", "ours_gamma1|r3|"),
        ("γ = 3", "ours_gamma3|r3|"), ("No identifier prefixes", "ours_no_prefix|r3|"),
        ("No value quantities", "ours_no_quantities|r3|"),
        ("Title words, quantities, identifiers", "ours_title_words_only|r3|"),
        ("Classical banding (k = 1)", "ours|"),
    ]
    res = {}
    for label, prefix in variants:
        rs = rows(b, prefix, k1_only=label.startswith("Classical"))
        res[label] = (best_f1star(rs)["F1star"], cheapest(rs, 0.80), cheapest(rs, 0.90))
    emit("## Candidate generation (Sect. 4.2, Fig. 2 (a)-(c), Table 4)")
    emit()
    emit("**Table 4.** Best mean F1* and interpolated FC (%) at target PC; '–': target not attained.")
    emit()
    table(["Variant", "Best F1*", "FC at PC .80 (%)", "FC at PC .90 (%)"],
          [[label, f3(f), pct(c80, 3 if c80 is not None and c80 < 0.01 else 1), pct(c90, 2)]
           for label, (f, c80, c90) in res.items()])
    ours = res["RaCo-LSH (γ = 2)"]
    emit("In-text:")
    emit()
    emit("- FC at PC 0.80: RaCo-LSH %s%%, MSMP %s%%, MSMP+ %s%% (%.0f× and %.0f× fewer)" % (
        pct(ours[1], 3), pct(res["MSMP"][1], 3), pct(res["MSMP+"][1], 3),
        res["MSMP"][1] / ours[1], res["MSMP+"][1] / ours[1]))
    emit("- FC at PC 0.90: RaCo-LSH %s%%, MSMP %s%%, MSMP+ %s%%" % (
        pct(ours[2], 2), pct(res["MSMP"][2], 2), pct(res["MSMP+"][2], 2)))
    k8 = b["ours|r3|k8"]
    emit("- k = 8 (r = 3): PQ %s, PC %s, F1* %s, FC %s%%" % (f3(k8["PQ"]), f3(k8["PC"]), f3(k8["F1star"]), pct(k8["frac"], 3)))
    for label in ("Unweighted", "No identifier prefixes", "Classical banding (k = 1)"):
        emit("- %s: FC at PC 0.80 is %.0f%% higher than RaCo-LSH" % (label, 100 * (res[label][1] / ours[1] - 1)))
    emit()


def matching():
    """Table 3 and the matching numbers of Sect. 4.3 / Appendix C.1."""
    mt, ms, c = load("matching.json"), load("msm.json"), load("checks.json")
    # MSMP(+): the LSH threshold whose candidate fraction is closest to 5%, the operating point
    # of MSMP+; FC is the cross-shop pairs MSM scores (before brand filtering): frac_scored
    def near5(prefix):
        k = min((k for k in ms if k.startswith(prefix)), key=lambda k: abs(ms[k]["frac"] - 0.05))
        return k, ms[k]
    (km, msmp), (kp, msmpp) = near5("msmp|"), near5("msmp_plus|")
    body = [("MSM", ms["msm|all"]["frac_scored"], ms["msm|all"]),
            ("MSMP (t = %s)" % km.split("|t")[1], msmp["frac_scored"], msmp),
            ("MSMP+ (t = %s)" % kp.split("|t")[1], msmpp["frac_scored"], msmpp)]
    body += [("RaCo-LSH (k = %d)" % k, mt["rf|r3|k%d" % k]["frac"], mt["rf|r3|k%d" % k]) for k in (8, 3, 1)]
    body += [("Forest, all cross-shop pairs", mt["rf|exhaustive"]["frac"], mt["rf|exhaustive"])]
    emit("## Matching (Sect. 4.3, Fig. 2 (d), Table 3)")
    emit()
    emit("**Table 3.** Mean final scores on the test splits; FC in % of all pairs; SD of F1.")
    emit()
    table(["Method", "FC (%)", "Prec.", "Rec.", "F1", "SD"],
          [[name, pct(fc, 2 if fc >= 0.01 else 3), f3(a["precision"]), f3(a["recall"]), f3(a["F1"]), f3(a["F1_sd"])]
           for name, fc, a in body])
    k1, k3, ex = mt["rf|r3|k1"], mt["rf|r3|k3"], mt["rf|exhaustive"]
    emit("In-text:")
    emit()
    emit("- k = 3: F1 %s (SD %s) at FC %s%%; exhaustive forest F1 %s at FC %s%% (%.0f× more pairs; %.0f%% of its F1)" % (
        f3(k3["F1"]), f3(k3["F1_sd"]), pct(k3["frac"], 3), f3(ex["F1"]), pct(ex["frac"], 2),
        ex["frac"] / k3["frac"], 100 * k3["F1"] / ex["F1"]))
    emit("- k = 1 vs k = 3: %.1f× more comparisons for %.3f additional F1" % (k1["frac"] / k3["frac"], k1["F1"] - k3["F1"]))
    emit("- k = 3: PC %s, recall %s: %.1f%% of gold pairs missed by blocking, %.1f%% by classification" % (
        f3(k3["PC"]), f3(k3["recall"]), 100 * (1 - k3["PC"]), 100 * (k3["PC"] - k3["recall"])))
    emit("- Full-catalogue prediction: %.2f s with RaCo-LSH (k = 3; minimum over %d bootstraps) vs %.2f s "
         "for all cross-shop pairs (minimum over %d) (%.0f-fold speedup)" % (
             c["full_predict_seconds"], metas["checks.json"]["n_boot"], c["full_exhaustive_seconds"],
             metas["checks.json"]["n_full_exhaustive"], c["full_exhaustive_seconds"] / c["full_predict_seconds"]))
    emit()


def external():
    """Table 5 (Appendix C.3)."""
    e = load("external.json")
    reps = [("Plain unweighted words", "minhash_words"), ("Typed unweighted", "typed_unweighted"),
            ("Typed IDF, no prefixes", "typed_idf2_no_prefix"), ("RaCo-LSH", "ours")]
    sets = ("Abt-Buy", "Amazon-Google")
    body = []
    for label, v in reps:
        cells = []
        for ds in sets:
            rs = rows(e, "%s|%s|" % (ds, v))
            cells.append("%s, %s" % (f3(best_f1star(rs)["F1star"]), pct(cheapest(rs, 0.90), 2)))
        body.append([label] + cells)
    emit("## External benchmarks (Sect. 4.3, Appendix C.3, Table 5)")
    emit()
    emit("**Table 5.** Mean over five hash seeds; each entry is (best F1*, interpolated FC (%) at PC 0.90), "
         "FC over all cross-source pairs.")
    emit()
    table(["Representation"] + list(sets), body)


if __name__ == "__main__":
    check_provenance()
    emit("# Numbers in the paper")
    emit()
    emit("Generated by `experiments/make_tables.py` from `results/*.json`; do not edit.")
    emit()
    data_sets(); blocking(); matching(); external()
    text = "\n".join(lines).rstrip() + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    print("written to", os.path.relpath(OUT, ROOT))
