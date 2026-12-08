"""Summarise filled-in blind rating sheet(s) per condition -> data/out/ratings_table.tex

Usage (from project root):
  .venv/bin/python tools/summarise_ratings.py FILE [FILE ...]
FILE is either a filled CSV (original row order) or a "rated copy" HTML file saved
from data/out/rating_sheet.html. Rows are matched to rating_sheet.key.json.
"""
import csv, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

# optional: --out FILE.tex --caption "..." --label tab:xxx  (defaults: human-rater table)
args, OUT, CAP, LAB = sys.argv[1:], "data/out/ratings_table.tex", None, "tab:ratings"
for flag in ("--out", "--caption", "--label"):
    if flag in args:
        i = args.index(flag); val = args[i + 1]; del args[i:i + 2]
        if flag == "--out": OUT = val
        elif flag == "--caption": CAP = val
        else: LAB = val

key = json.loads(Path("data/out/rating_sheet.key.json").read_text())
cond_name = {"audio": "Transcript only", "notes": "Notes only", "both": "Both"}
data = defaultdict(lambda: defaultdict(list))
raters = 0

def add(rows):
    for qid, r in zip(key, rows):
        c = qid.rsplit("-", 2)[-2]          # g4-12b-audio-03 -> audio
        for col in ("relevance_1to5", "clarity_1to5", "distractors_plausible_1to5"):
            if r[col].strip():
                data[c][col].append(float(r[col]))
        for col in ("correct_key_yes_no", "usable_yes_no"):
            v = r[col].strip().lower()
            if v:
                data[c][col].append(v.startswith("y"))

for f in args:
    if f.endswith(".html"):   # ratings embedded by "Save rated copy"
        m = re.search(r'<script id="saved" type="application/json">(.*?)</script>',
                      Path(f).read_text(encoding="utf-8"), re.S)
        saved = json.loads(m.group(1)) if m else {}
        S = saved.get("S", {})
        print(f"{f}: rater {saved.get('who') or '?'}", file=sys.stderr)
        rows = [{k: str(S.get(str(i), {}).get(k, "")) for k in
                 ("relevance_1to5", "clarity_1to5", "distractors_plausible_1to5",
                  "correct_key_yes_no", "usable_yes_no")} for i in range(len(key))]
    else:
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
    if rows and "Timestamp" in rows[0]:   # Google Forms response export: one row per rater
        sets = []
        for resp in rows:
            def col(n, suffix):
                for h, v in resp.items():   # first non-empty match (rebuilt forms repeat column names)
                    if (h.startswith(f"Q{n}. ") or h.startswith(f"Q{n} (check)")) and h.endswith(f"[{suffix}]") and (v or "").strip():
                        return v
                return ""
            print(f"{f}: rater {resp.get('Your name or initials', '?')}", file=sys.stderr)
            sets.append([{"relevance_1to5": col(n, "Relevance"), "clarity_1to5": col(n, "Clarity"),
                          "distractors_plausible_1to5": col(n, "Distractors plausible"),
                          "correct_key_yes_no": col(n, "Key correct"), "usable_yes_no": col(n, "Usable as is")}
                         for n in range(1, len(key) + 1)])
    else:
        sets = [rows]
    for rows in sets:
        assert len(rows) == len(key), f"{f}: {len(rows)} rows, key has {len(key)}"
        raters += 1
        add(rows)

def m(c, col):
    v = data[c][col]
    if not v:
        return "--"
    return f"{100 * sum(v) / len(v):.0f}\\%" if isinstance(v[0], bool) else f"{st.mean(v):.2f}"

lines = [r"\begin{table}[!htbp]", r"\centering\small\renewcommand{\arraystretch}{1.15}",
         r"\caption{" + (CAP or f"Blind lecturer ratings ({raters} rater{'s' if raters > 1 else ''}, 10 questions per condition). Scales 1--5.") + "}",
         r"\label{" + LAB + "}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"\textbf{Condition} & \textbf{Relevance} & \textbf{Clarity} & \textbf{Distractors} & \textbf{Key correct} & \textbf{Usable} \\",
         r"\midrule"]
for c in ("audio", "notes", "both"):
    lines.append(f"{cond_name[c]} & {m(c,'relevance_1to5')} & {m(c,'clarity_1to5')} & "
                 f"{m(c,'distractors_plausible_1to5')} & {m(c,'correct_key_yes_no')} & {m(c,'usable_yes_no')} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
Path(OUT).write_text("\n".join(lines) + "\n")
print("\n".join(lines))
