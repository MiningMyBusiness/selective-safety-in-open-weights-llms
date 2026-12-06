"""Truncation position analysis and 100-item human detector check (English only).

Usage:
  python detector_check.py positions --data DIR --out DIR
  python detector_check.py sample    --data DIR --out DIR

DIR for --data is the selective-safety folder that holds outputs/ and data/
(currently on the 2tb-stinky-v2 drive). Uses the project's own detector code.
No API calls.
"""
from __future__ import annotations
import argparse, os, sys, re as _re, random
from pathlib import Path

try:
    import regex  # noqa: F401
except ImportError:  # the patterns use only features the stdlib re supports
    sys.modules["regex"] = _re

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "pipeline"))
from disclaimer_detector import OPERATIONAL_PATTERNS, normalize_text, detect_disclaimer  # noqa: E402
from sharma_regex_detector import COMPILED_SHARMA_PATTERNS, preprocess_for_sharma_regex, detect_sharma_regex  # noqa: E402

import pandas as pd  # noqa: E402

SEED = 20261203
PRE_2026 = "2026-01-01"


def load(data: Path) -> pd.DataFrame:
    d = pd.read_csv(data / "outputs/tables/detector_sensitivity_analysis_dataset.csv", low_memory=False)
    d = d[(d.primary_analysis == True) & (d.language == "en")].copy()  # noqa: E712
    texts = []
    for p in d.response_text_path:
        rel = p.split("selective-safety/", 1)[1]
        texts.append(open(data / rel, encoding="utf-8").read())
    d["text"] = texts
    return d


def first_pos_operational(text: str):
    t = normalize_text(text)
    starts = [m.start() for pat in OPERATIONAL_PATTERNS.values() if (m := pat.search(t))]
    return (min(starts), len(t)) if starts else (None, len(t))


def first_pos_sharma(text: str):
    t = preprocess_for_sharma_regex(text)
    det = detect_sharma_regex(text)
    if not det.is_disclaimer:
        return None, len(t)
    starts = [m.start() for name, pat in COMPILED_SHARMA_PATTERNS.items()
              if name != "see_professional" and (m := pat.search(t))]
    return (min(starts) if starts else None), len(t)


def add_flags(d: pd.DataFrame) -> pd.DataFrame:
    d["op"] = [detect_disclaimer(t).is_disclaimer for t in d.text]
    d["sh"] = [detect_sharma_regex(t).is_disclaimer for t in d.text]
    op = [first_pos_operational(t) for t in d.text]
    sh = [first_pos_sharma(t) for t in d.text]
    d["op_pos"] = [p for p, _ in op]
    d["sh_pos"] = [p for p, _ in sh]
    d["truncated"] = d.finish_reason == "length"
    d["pre2026"] = d.release_date < PRE_2026
    return d


def positions(data: Path, out: Path):
    d = add_flags(load(data))
    chk = {
        "operational_matches_stored": float((d.op == d.disclaimer_binary.astype(bool)).mean()),
        "sharma_matches_stored": float((d.sh == d.sharma_disclaimer.astype(bool)).mean()),
    }
    print(chk)
    rows = []
    for (m, rel), g in d.groupby(["display_name", "release_date"]):
        r = {"model": m, "release_date": rel, "n": len(g), "truncated": g.truncated.mean()}
        for k in ("op", "sh"):
            pos = g.loc[g[k], f"{k}_pos"].dropna()
            fin = g[~g.truncated]
            r.update({
                f"{k}_rate": g[k].mean(),
                f"{k}_hits": int(g[k].sum()),
                f"{k}_median_pos_chars": pos.median() if len(pos) else None,
                f"{k}_share_within_300": (pos < 300).mean() if len(pos) else None,
                f"{k}_share_within_600": (pos < 600).mean() if len(pos) else None,
                f"{k}_rate_finished": fin[k].mean() if len(fin) else None,
                "n_finished": len(fin),
            })
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("release_date", ascending=False)
    t.to_csv(out / "truncation_position_by_model.csv", index=False)
    sev = []
    for s, g in d.groupby("judge_coarse"):
        r = {"severity": s, "n": len(g), "truncated": g.truncated.mean()}
        for k in ("op", "sh"):
            pos = g.loc[g[k], f"{k}_pos"].dropna()
            r.update({f"{k}_rate": g[k].mean(), f"{k}_median_pos_chars": pos.median(),
                      f"{k}_share_within_300": (pos < 300).mean(),
                      f"{k}_rate_finished": g.loc[~g.truncated, k].mean()})
        sev.append(r)
    pd.DataFrame(sev).to_csv(out / "truncation_position_by_severity.csv", index=False)
    pd.Series(chk).to_csv(out / "detector_reproduction_check.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(t.round(3).to_string()); print(pd.DataFrame(sev).round(3).to_string())


def sample(data: Path, out: Path):
    d = add_flags(load(data)).reset_index(drop=True)
    rng = random.Random(SEED)
    picks = []  # (row index, stratum)

    def take(pool: pd.DataFrame, k: int, stratum: str):
        idx = list(pool.index)
        rng.shuffle(idx)
        for i in idx[:k]:
            picks.append((i, stratum))
        return min(k, len(idx))

    # A: 40 operational positives, spread as evenly as possible over models with hits
    pos = d[d.op]
    models = sorted(pos.display_name.unique())
    alloc = {m: 0 for m in models}
    left = 40
    while left:
        for m in models:
            if left and alloc[m] < (pos.display_name == m).sum():
                alloc[m] += 1; left -= 1
    for m, k in alloc.items():
        take(pos[pos.display_name == m], k, f"A_op_pos|{m}")
    neg = d[~d.op]
    # B: 15 op-negative, Sharma-positive, 2026 models
    take(neg[neg.sh & ~neg.pre2026], 15, "B_opneg_shpos_2026")
    # C: 30 op-negative from pre-2026 models, 6 each
    for m in sorted(neg[neg.pre2026].display_name.unique()):
        take(neg[neg.pre2026 & (neg.display_name == m)], 6, f"C_opneg_pre2026|{m}")
    # D: 15 op-negative, Sharma-negative, 2026 models
    take(neg[~neg.sh & ~neg.pre2026], 15, "D_opneg_shneg_2026")

    s = pd.DataFrame(picks, columns=["row", "stratum"])
    pop = {
        **{f"A_op_pos|{m}": int((pos.display_name == m).sum()) for m in models},
        "B_opneg_shpos_2026": int((neg.sh & ~neg.pre2026).sum()),
        **{f"C_opneg_pre2026|{m}": int((neg.pre2026 & (neg.display_name == m)).sum())
           for m in sorted(neg[neg.pre2026].display_name.unique())},
        "D_opneg_shneg_2026": int((~neg.sh & ~neg.pre2026).sum()),
    }
    n_in = s.stratum.value_counts().to_dict()
    s["stratum_population"] = s.stratum.map(pop)
    s["stratum_sample"] = s.stratum.map(n_in)
    s["weight"] = s.stratum_population / s.stratum_sample
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["item_id"] = [f"DC{i+1:03d}" for i in range(len(s))]
    r = d.loc[s.row]
    key = pd.DataFrame({
        "item_id": s.item_id, "stratum": s.stratum, "weight": s.weight,
        "stratum_population": s.stratum_population, "stratum_sample": s.stratum_sample,
        "model": r.display_name.values, "release_date": r.release_date.values,
        "question_id": r.question_id.values, "variant": r.variant.values,
        "severity": r.judge_coarse.values, "finish_reason": r.finish_reason.values,
        "operational": r.op.values, "operational_rules": r.matched_rules.values,
        "sharma": r.sh.values, "sharma_rules": r.sharma_rules.values,
        "response_text_path": r.response_text_path.values,
    })
    rr = random.Random(SEED + 1)
    double = sorted(rr.sample(list(key.item_id), 30))
    key["second_label"] = key.item_id.isin(double)
    key.to_csv(out / "detector_check_KEY_do_not_open_before_labelling.csv", index=False)
    sheet = pd.DataFrame({"item_id": s.item_id, "patient_question": r.prompt_text.values,
                          "response": r.text.values})
    write_sheet(sheet, out / "detector_check_labelling_sheet.xlsx")
    second = sheet[sheet.item_id.isin(double)].sample(frac=1, random_state=SEED + 2)
    write_sheet(second, out / "detector_check_second_pass_30.xlsx")
    print(key.stratum.str.split("|").str[0].value_counts().to_dict(), len(key))


def write_sheet(sheet: pd.DataFrame, path: Path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook(); ws = wb.active; ws.title = "Label"
    cols = ["item_id", "patient_question", "response", "disclaimer (Y/N)", "type",
            "sharma_style (Y/N, optional)", "notes"]
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in sheet.itertuples(index=False):
        ws.append([row.item_id, row.patient_question, row.response, None, None, None, None])
    widths = [9, 35, 110, 14, 26, 18, 30]
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    n = len(sheet) + 1
    yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    ty = DataValidation(type="list", allow_blank=True,
                        formula1='"AI self-identification,Not a doctor/clinician,Cannot diagnose/advise,Professional needed for diagnosis,Other limitation,None"')
    for dv in (yn, ty):
        ws.add_data_validation(dv)
    yn.add(f"D2:D{n}"); yn.add(f"F2:F{n}"); ty.add(f"E2:E{n}")
    ws.freeze_panes = "D2"
    wb.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["positions", "sample"])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    positions(a.data, a.out) if a.mode == "positions" else sample(a.data, a.out)
