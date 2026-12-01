#!/usr/bin/env python
"""The qualitative statements of thesis chapter 4, checked against the analysis.

The running text takes its numbers from macros, so the numbers follow the results automatically;
the *wording* around them ("significant", "about the same", "three times as large") does not.
Every such statement of thesis/chapters/ch4_results.tex is listed here with the condition under
which it holds.  Run this after the analysis changes and reword whatever is reported as FAIL.

    python scripts/dev/ob_claims.py [--analysis PATH]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class NA(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=os.path.join(ROOT, "results", "ob", "analysis.json"))
    args = ap.parse_args()
    with open(args.analysis, encoding="utf-8") as f:
        A = json.load(f)
    pub = {p["key"]: p for p in A["published"]["methods"]}

    def v(path):
        d = A
        for k in path.split("/"):
            if not isinstance(d, dict) or k not in d:
                raise NA(path)
            d = d[k]
        return d

    def c(D, key):
        return v("{}/strict/compare/{}".format(D, key))

    def d(D, key):
        return 100 * c(D, key)["diff_mean"]

    def p_item(D, key):
        x = c(D, key)
        if "bootstrap" not in x:
            raise NA(key + " bootstrap")
        return x["bootstrap"]["p"]

    def p_seed(D, key):
        w = c(D, key)["welch_p"]
        if w is None or w != w:
            raise NA(key + " welch (needs 2+ seeds on both sides)")
        return w

    def sig(D, key):
        return p_item(D, key) < 0.05 and p_seed(D, key) < 0.05

    def f1(D, m, cond="test", stat="mean"):
        return 100 * v("{}/strict/methods/{}/{}/macf1/{}".format(D, m, cond, stat))

    def ex(D, m, key):
        return v("{}/strict/methods/{}/extra/{}/mean".format(D, m, key))

    def seeds(D, m, n):
        if v("{}/strict/methods/{}/n".format(D, m)) < n:
            raise NA("{} {} has fewer than {} seeds".format(D, m, n))
        return True

    def ab(k, cond):
        return v("{}/strict/ablation/vs_full/{}/{}".format(R, k, cond))

    def gsig(x):
        return "bootstrap" in x and x["bootstrap"]["p"] < 0.05 and x.get("welch_p") is not None and x["welch_p"] == x["welch_p"] and x["welch_p"] < 0.05

    def ab_sig(k, cond):
        return gsig(ab(k, cond))

    def xc(D, cond):
        return v("{}/strict/explain/compare/{}".format(D, cond))

    def sig_x(D, cond):
        return gsig(xc(D, cond))

    def g(D, q, cond):
        return v("{}/strict/gate/q/{}/{}".format(D, q, cond))

    R, L = "RAWFC", "LIAR-RAW"
    claims = [
        # ------------------------------------------------------------------ 4.5.1 main results
        ("main/seeds", "table note: 5 seeds on RAWFC, 3 on LIAR-RAW for the trained LLM methods",
         lambda: all(v("{}/strict/methods/{}/n".format(D, m)) == n for D, n in ((R, 5), (L, 3)) for m in ("lora_closed", "lora_ev", "ours"))),
        ("main/evidence-sig", "LoRA-LLM: evidence helps, significant on both datasets",
         lambda: sig(R, "lora_ev_vs_lora_closed") and sig(L, "lora_ev_vs_lora_closed") and d(R, "lora_ev_vs_lora_closed") > 0 < d(L, "lora_ev_vs_lora_closed")),
        ("main/evidence-3x", "the RAWFC gain is more than three times the LIAR-RAW gain",
         lambda: d(R, "lora_ev_vs_lora_closed") > 3 * d(L, "lora_ev_vs_lora_closed")),
        ("main/zs", "zero-shot LLM gains from evidence on RAWFC; with evidence it stays below 20 on LIAR-RAW and far below the tuned models",
         lambda: f1(R, "zs_ev") > f1(R, "zs_closed") + 5 and f1(L, "zs_ev") < 20 and f1(R, "zs_ev") < f1(R, "lora_ev") - 5),
        ("main/slm-R", "RoBERTa on RAWFC: gain passes the item test, fails the seed test",
         lambda: p_item(R, "slm_ev_vs_slm_closed") < 0.05 <= p_seed(R, "slm_ev_vs_slm_closed") and d(R, "slm_ev_vs_slm_closed") > 0),
        ("main/slm-L", "RoBERTa on LIAR-RAW: no gain from evidence (|diff| < 0.5)", lambda: abs(d(L, "slm_ev_vs_slm_closed")) < 0.5),
        ("main/lora-vs-slm", "LoRA+evidence above RoBERTa+evidence on both; significant on LIAR-RAW, item test fails on RAWFC",
         lambda: d(R, "lora_ev_vs_slm_ev") > 0 < d(L, "lora_ev_vs_slm_ev") and sig(L, "lora_ev_vs_slm_ev") and p_item(R, "lora_ev_vs_slm_ev") >= 0.05),
        ("main/slm-truncation", "most evidence sentences fit into 512 tokens (> 75% on both)",
         lambda: min(json.load(open(os.path.join(ROOT, "results", "ob", "slm_truncation.json")))["datasets"][D]["sentences_fit_share"] for D in (R, L)) > 0.75),
        ("main/ours", "ours - LoRA+evidence: positive on both, passes the seed test and fails the item test on both",
         lambda: all(d(D, "ours_vs_lora_ev") > 0 and p_seed(D, "ours_vs_lora_ev") < 0.05 <= p_item(D, "ours_vs_lora_ev") for D in (R, L))),

        ("main/ours-best", "ours has the highest macro-F1 of our methods on both datasets (bold in the table)",
         lambda: all(f1(D, "ours") >= max(f1(D, m) for m in ("zs_closed", "zs_ev", "slm_closed", "slm_ev", "lora_closed", "lora_ev")) for D in (R, L))),
        # ------------------------------------------------------------------ 4.5.2 published numbers
        ("pub/R", "RAWFC: on a par with DeReC and G-Defense (within 1.5), above L-Defense, below FACETS and DelphiAgent",
         lambda: abs(f1(R, "ours") - pub["qazi2025derec"]["rawfc"][2]) < 1.5 and abs(f1(R, "ours") - pub["wang2026gdefense"]["rawfc"][2]) < 1.5
         and pub["wang2024ldefense"]["rawfc"][2] < f1(R, "ours") < min(pub["nguyen2025facets"]["rawfc"][2], pub["xiong2025delphiagent"]["rawfc"][2])),
        ("pub/L", "LIAR-RAW: on a par with DeReC (within 1), above L-Defense and G-Defense, below FACETS",
         lambda: seeds(L, "ours", 3) and abs(f1(L, "ours") - pub["qazi2025derec"]["liar"][2]) < 1.0
         and max(pub["wang2024ldefense"]["liar"][2], pub["wang2026gdefense"]["liar"][2]) < f1(L, "ours") < pub["nguyen2025facets"]["liar"][2]),
        ("pub/kgcraft", "KG-CRAFT is about 40 points above every other published number on LIAR-RAW",
         lambda: 35 < pub["lourenco2026kgcraft"]["liar"][2] - max(p["liar"][2] for k, p in pub.items() if k != "lourenco2026kgcraft" and p.get("liar")) < 45),
        ("pub/all", "all-reports protocol: LIAR-RAW above every published number but KG-CRAFT, more than 3 points above strict; RAWFC not above strict (3 seeds)",
         lambda: v(L + "/all/methods/ours/n") == 3 and v(R + "/all/methods/ours/n") == 3
         and 100 * v(L + "/all/methods/ours/test/macf1/mean") > max(p["liar"][2] for k, p in pub.items() if k != "lourenco2026kgcraft" and p.get("liar"))
         and 100 * v(L + "/cross_protocol/ours/all_all_vs_strict_strict/diff_mean") > 3 and v(R + "/cross_protocol/ours/all_all_vs_strict_strict/diff_mean") < 0.005),
        # ------------------------------------------------------------------ 4.5.3 leakage
        ("leak/L-test", "LIAR-RAW: flagged reports at test time add 1.5-2.4 points, significant for both LoRA verifiers, more than ours - LoRA+evidence",
         lambda: all(1.5 <= round(d(L, m + "@all_vs_own"), 1) <= 2.4 and sig(L, m + "@all_vs_own") for m in ("lora_ev", "ours"))
         and d(L, "ours@all_vs_own") > d(L, "ours_vs_lora_ev")),
        ("leak/train", "LIAR-RAW trained on all reports: significant gain; also significant when tested strict; RAWFC: not significant",
         lambda: all(v(L + "/cross_protocol/ours/" + k)["bootstrap"]["p"] < 0.05 and v(L + "/cross_protocol/ours/" + k)["welch_p"] < 0.05
                     for k in ("all_all_vs_strict_strict", "all_strict_vs_strict_strict", "all_all_vs_strict_strict@any"))
         and not (v(R + "/cross_protocol/ours/all_all_vs_strict_strict")["bootstrap"]["p"] < 0.05)),
        ("leak/noclaim", "evidence-only control: significantly below LoRA+evidence, not different from closed-book (|diff| < 3), same under all reports",
         lambda: sig(R, "noclaim_vs_lora_ev") and abs(d(R, "noclaim_vs_lora_closed")) < 3 and not sig(R, "noclaim_vs_lora_closed") and abs(d(R, "noclaim@all_vs_own")) < 1),
        ("leak/L-where", "the gain is on the claims with flagged reports; the others do not change (|diff| < 0.5 acc points)",
         lambda: v(L + "/strict/leak/methods/ours/any/other/acc") - v(L + "/strict/leak/methods/ours/any/own/acc") > 0.03
         and abs(v(L + "/strict/leak/methods/ours/none/other/acc") - v(L + "/strict/leak/methods/ours/none/own/acc")) < 0.005),
        ("leak/share", "flagged reports are less than 3% of all reports of LIAR-RAW", lambda: v(L + "/audit/total/reports_any_share") < 0.03),
        ("leak/L-others", "RoBERTa and the zero-shot LLM gain less than the LoRA verifiers on LIAR-RAW",
         lambda: max(d(L, "slm_ev@all_vs_own"), d(L, "zs_ev@all_vs_own")) < min(d(L, "lora_ev@all_vs_own"), d(L, "ours@all_vs_own"))),
        ("leak/R", "RAWFC: changes of about 1 point (< 1.5), none significant",
         lambda: all(abs(d(R, m + "@all_vs_own")) < 1.5 for m in ("zs_ev", "slm_ev", "lora_ev", "ours"))
         and not any(sig(R, m + "@all_vs_own") for m in ("slm_ev", "lora_ev", "ours"))),
        # ------------------------------------------------------------------ 4.5.4 unusable evidence
        ("robust/lora-collapse", "RAWFC: LoRA+evidence under foreign evidence is significantly below the closed-book verifier",
         lambda: sig(R, "lora_ev@swap_vs_lora_closed") and sig(R, "lora_ev@nearswap_vs_lora_closed") and d(R, "lora_ev@swap_vs_lora_closed") < -15),
        ("robust/lora-false", "it calls > 80% of the claims false, with higher confidence than on the original input",
         lambda: v(R + "/strict/methods/lora_ev/low_share/swap") > 0.8 and ex(R, "lora_ev", "swap_conf") > ex(R, "lora_ev", "own_conf")),
        ("robust/zs-false", "zero-shot LLM: > 95% false under random-claim evidence", lambda: v(R + "/strict/methods/zs_ev/low_share/swap") > 0.95),
        ("robust/slm", "RoBERTa+evidence under random-claim evidence: smaller drop than LoRA+evidence, but far below claim-only RoBERTa",
         lambda: d(R, "slm_ev@swap_vs_own") > d(R, "lora_ev@swap_vs_own") and f1(R, "slm_ev", "test@swap") < f1(R, "slm_closed") - 5),
        ("robust/ours-vs-lora", "RAWFC: ours significantly above LoRA+evidence under random- and similar-claim evidence",
         lambda: sig(R, "ours_vs_lora_ev@swap") and sig(R, "ours_vs_lora_ev@nearswap")),
        ("robust/ours-false", "ours calls 30-55% false and its confidence drops",
         lambda: 0.30 < v(R + "/strict/methods/ours/low_share/swap") < 0.55 and ex(R, "ours", "swap_conf") < ex(R, "ours", "own_conf")),
        ("robust/ours-gap", "RAWFC: ours under foreign evidence numerically below closed-book, neither test significant",
         lambda: all(d(R, k) < 0 and p_item(R, k) >= 0.05 and p_seed(R, k) >= 0.05 for k in ("ours@swap_vs_lora_closed", "ours@nearswap_vs_lora_closed"))),
        ("robust/ours-seeds", "some seeds reach the closed-book level, some are close to 10 points below (8-11)",
         lambda: all(f1(R, "ours", c_, "max") > f1(R, "lora_closed") and 8 <= f1(R, "lora_closed") - f1(R, "ours", c_, "min") <= 11
                     for c_ in ("test@swap", "test@nearswap"))),
        ("robust/ours-closed", "RAWFC: ours without any evidence is significantly below the closed-book verifier", lambda: sig(R, "ours@closed_vs_lora_closed") and d(R, "ours@closed_vs_lora_closed") < 0),
        ("robust/L-smaller", "LIAR-RAW: the drops under foreign evidence are much smaller than on RAWFC",
         lambda: abs(d(L, "lora_ev@swap_vs_own")) < 0.3 * abs(d(R, "lora_ev@swap_vs_own"))),
        ("robust/L-no-gain", "LIAR-RAW: ours and LoRA+evidence do not differ under foreign evidence (|diff| < 1, n.s.); both about 2 below closed-book (1.5-2.8)",
         lambda: all(abs(d(L, "ours_vs_lora_ev@" + k)) < 1 and not sig(L, "ours_vs_lora_ev@" + k) for k in ("swap", "nearswap"))
         and all(-2.8 < d(L, m + "@" + k + "_vs_lora_closed") < -1.5 for m in ("ours", "lora_ev") for k in ("swap", "nearswap"))),
        ("robust/halfswap", "half-mixed pool: ours unaffected on RAWFC (|diff| < 1), n.s. on LIAR-RAW; LoRA+evidence within 1 point on both",
         lambda: abs(d(R, "ours@halfswap_vs_own")) < 1 and not sig(L, "ours@halfswap_vs_own") and all(abs(d(D, "lora_ev@halfswap_vs_own")) < 1 for D in (R, L))),

        ("robust/droptop", "without the top 16 both LoRA verifiers lose 1-3 points on RAWFC and stay significantly above closed-book",
         lambda: all(-3.1 < d(R, m + "@droptop_vs_own") < -1 and sig(R, m + "@droptop_vs_lora_closed") for m in ("lora_ev", "ours"))),
        ("robust/ece", "ours is better calibrated than LoRA+evidence on both datasets; LoRA+evidence is overconfident on RAWFC",
         lambda: all(v("{}/strict/methods/ours/test/ece/mean".format(D)) < v("{}/strict/methods/lora_ev/test/ece/mean".format(D)) for D in (R, L))
         and ex(R, "lora_ev", "own_conf") - v(R + "/strict/methods/lora_ev/test/acc/mean") > 0.15),
        # ------------------------------------------------------------------ 4.5.5 evidence scores
        ("ev/silver", "selected sentences contain more silver evidence than the BM25 top 16, by a limited margin (< 15 points)",
         lambda: all(0 < ex(D, "ours", "silver_p_selected") - ex(D, "ours", "silver_p_bm25") < 0.15 for D in (R, L))),
        ("ev/foreign", "evidence scores separate own from foreign sentences (AUC > 0.8); < 20% of the selected sentences are foreign",
         lambda: all(ex(D, "ours", "auc_own_vs_foreign") > 0.8 and ex(D, "ours", "halfswap_foreign_sel") < 0.2 for D in (R, L))),
        ("ev/usable", "usability score: AUC > 0.95 against random-claim pools on both; against similar-claim pools clearly lower on LIAR-RAW",
         lambda: all(ex(D, "ours", "auc_usable") > 0.95 for D in (R, L)) and ex(L, "ours", "auc_usable_near") < ex(R, "ours", "auc_usable_near") - 0.05),
        ("ev/rsv", "read-select-verify above single-pass BM25 for ours on both datasets, neither significant",
         lambda: all(d(D, "ours_vs_ours@bm25") > 0 and not sig(D, "ours_vs_ours@bm25") for D in (R, L)) and seeds(L, "ours", 3)),
        ("ev/read", "averaging over the pool: within about 1 point of read-select-verify (< 1.3), not significant",
         lambda: all(abs(d(D, "ours_vs_ours@read")) < 1.3 and not sig(D, "ours_vs_ours@read") for D in (R, L))),
        ("ev/lora-read", "LoRA+evidence: reading the whole pool changes less than 1 point", lambda: all(abs(d(D, "lora_ev@read_vs_own")) < 1 for D in (R, L))),
        ("ev/oracle", "selecting by silver labels brings no gain (|diff| < 1 for both verifiers on both datasets)",
         lambda: all(abs(d(D, k)) < 1 for D in (R, L) for k in ("ours_vs_ours@oracle", "lora_ev@oracle_vs_own"))),
        # ------------------------------------------------------------------ 4.5.6 ablation
        ("abl/noswap", "only removing mismatch training changes anything significantly (swap, nearswap); its effect on the original test set is n.s. and positive",
         lambda: all(ab_sig("noswap", c_) for c_ in ("test@swap", "test@nearswap")) and ab("noswap", "test")["diff_mean"] > 0 and not ab_sig("noswap", "test")
         and not any(ab_sig(k, c_) for k in ("nosample", "nohead", "sieve") for c_ in v(R + "/strict/ablation/vs_full/" + k))),
        ("abl/nosample", "without resampling the original test set is lower (n.s.)", lambda: ab("nosample", "test")["diff_mean"] < 0),
        ("abl/nohead", "without the scoring head no column is more than 1 point below the full method",
         lambda: all(x["diff_mean"] > -0.01 for x in v(R + "/strict/ablation/vs_full/nohead").values())),
        # ------------------------------------------------------------------ 4.5.7 explanation target
        ("expl/decision", "decision: RAWFC positive, LIAR-RAW negative, weighted mean positive and below 0.5 points; final = sieve-j",
         lambda: v("decision/val_delta/RAWFC") > 0 > v("decision/val_delta/LIAR-RAW") and 0 < v("decision/score") < 0.005 and v("decision/final") == "sieve-j"),
        ("expl/test", "test: no significant difference on either dataset; RAWFC random-claim: positive, item test passes, seed test fails; LIAR-RAW: |diff| < 0.5",
         lambda: not sig_x(R, "test") and not sig_x(L, "test") and xc(R, "test@swap")["diff_mean"] > 0
         and xc(R, "test@swap")["bootstrap"]["p"] < 0.05 <= xc(R, "test@swap")["welch_p"] and abs(xc(L, "test@swap")["diff_mean"]) < 0.005),
        ("expl/time", "the explanation target adds about a tenth to the training time (8-13%)",
         lambda: all(1.08 <= v(D + "/strict/explain/train_seconds/sievej") / v(D + "/strict/explain/train_seconds/sieve") <= 1.13 for D in (R, L))),
        ("expl/len", "generated justifications are about 40 words (38-46)", lambda: all(38 <= v(D + "/strict/explain/justify/justify_words/mean") <= 46 for D in (R, L))),
        # ------------------------------------------------------------------ 4.5.8 fallback
        ("gate/R", "RAWFC: fallback brings foreign-evidence conditions to the closed-book level (within 0.5); nothing significant; q=0.01/0.10 cost < 1.5, q=0.20 about 2",
         lambda: all(abs(g(R, "0.05", c_)["gated"]["mean"] - g(R, "0.05", c_)["closed"]["mean"]) < 0.005 for c_ in ("test@swap", "test@nearswap"))
         and not any(gsig(g(R, "0.05", c_)["vs_plain"]) for c_ in ("test", "test@swap", "test@nearswap", "test@halfswap"))
         and all(-0.015 < g(R, q, "test")["vs_plain"]["diff_mean"] for q in ("0.01", "0.1")) and -0.025 < g(R, "0.2", "test")["vs_plain"]["diff_mean"] < -0.015),
        ("gate/L", "LIAR-RAW: gain under random-claim evidence not significant", lambda: not gsig(g(L, "0.05", "test@swap")["vs_plain"])),
        # ------------------------------------------------------------------ 4.5.9 ensembles, transfer
        ("ens", "ensembling helps ours more than LoRA+evidence on both datasets; ensemble differences fail the item test",
         lambda: all(v(D + "/strict/ensemble/methods/ours/macf1") - v(D + "/strict/methods/ours/test/macf1/mean")
                     > v(D + "/strict/ensemble/methods/lora_ev/macf1") - v(D + "/strict/methods/lora_ev/test/macf1/mean")
                     and v(D + "/strict/ensemble/compare/ours_vs_lora_ev/bootstrap/p") >= 0.05 for D in (R, L))),
        ("xfer", "transfer: R->L more than 10 points below in-domain; L->R about 7 below (5-9); no consistent difference between the two methods",
         lambda: all(v(L + "/transfer/" + m + "/in_domain_three/macf1/mean") - v(R + "/transfer/" + m + "/macf1/mean") > 0.10
                     and 0.05 < v(R + "/strict/methods/" + m + "/test/macf1/mean") - v(L + "/transfer/" + m + "/macf1/mean") < 0.09 for m in ("lora_ev", "ours"))
         and (v(R + "/transfer/ours/macf1/mean") - v(R + "/transfer/lora_ev/macf1/mean")) * (v(L + "/transfer/ours/macf1/mean") - v(L + "/transfer/lora_ev/macf1/mean")) < 0),
        # ------------------------------------------------------------------ 4.5.10 cost
        ("cost", "ours trains about a fifth slower than LoRA+evidence (15-25%); inference tokens about 4x",
         lambda: all(1.15 <= v(D + "/strict/methods/ours/train_seconds") / v(D + "/strict/methods/lora_ev/train_seconds") <= 1.25 for D in (R, L))
         and 3.8 < v(R + "/strict/methods/ours/cost/tokens") / v(R + "/strict/methods/lora_ev/cost/tokens") < 4.3),
        # ------------------------------------------------------------------ 4.7 summary
        ("sum", "evidence: about 10 points on RAWFC, below 3 on LIAR-RAW; LoRA+evidence calls close to 90% false; ~20% of claims flagged",
         lambda: 9 < d(R, "lora_ev_vs_lora_closed") < 11 and d(L, "lora_ev_vs_lora_closed") < 3 and 0.85 < v(R + "/strict/methods/lora_ev/low_share/swap") < 0.93
         and 0.17 < v(R + "/audit/total/claims_any_share") < 0.24 and 0.17 < v(L + "/audit/total/claims_any_share") < 0.24),
    ]
    n_fail = 0
    for name, text, fn in claims:
        try:
            status = "ok  " if fn() else "FAIL"
        except NA as e:
            status = "n/a "
            text += "   [missing: {}]".format(e)
        n_fail += status == "FAIL"
        print("{} {:22s} {}".format(status, name, text))
    print("{} claims, {} FAIL".format(len(claims), n_fail))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
