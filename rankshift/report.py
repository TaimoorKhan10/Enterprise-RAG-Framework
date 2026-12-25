"""A self-contained report with no scripts, remote resources or source text."""

from html import escape

STYLE = """
:root{color-scheme:light;font-family:Arial,sans-serif;color:#19232b;background:#f5f7f9}
body{max-width:1120px;margin:auto;padding:4vw 4vw 50px}
header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #ccd4dc;padding:12px 0}
strong{letter-spacing:-1px;font-size:23px}h1{font-size:clamp(26px,4vw,44px);letter-spacing:-.04em;margin:32px 0 10px}
p,small{color:#475768;line-height:1.55}small{font-size:14px}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0}
article{background:#172b35;color:#fff;border-radius:10px;padding:18px}
article b{color:#74e6c6;font:600 clamp(18px,3vw,30px) monospace;display:block;margin:10px 0}
article small{color:#c9d7de}
main{overflow:auto;margin:16px 0 22px;border:1px solid #d7dee4;border-radius:9px}
table{width:100%;border-collapse:collapse;text-align:left;font-size:15px;background:white}
th,td{padding:14px 12px;border-bottom:1px solid #e2e8ed;vertical-align:top}
th{background:#e9eef2}td{max-width:250px;overflow-wrap:anywhere}td.num{font:15px monospace;white-space:nowrap}
.down td:nth-child(2),.mixed td:nth-child(2){color:#ab3029}.up td:nth-child(2){color:#087657}
label{margin-right:18px;line-height:2}input{accent-color:#0e735d}
#required:checked~main tr.covered{display:none}
#failed:checked~main tr.up,#failed:checked~main tr.flat,#lost:checked~main tr.none{display:none}
@media(max-width:620px){section{grid-template-columns:1fr}article{padding:14px}article b{display:inline-block;margin:0 16px}}
@media print{input,label{display:none}main{overflow:visible}tr{break-inside:avoid}td,td.num,th{font-size:10px;padding:5px}}
"""


def html(report):
    n = report["queries"]
    failures = report["regressions"]
    k = report["k"]
    missing = report["missing"]
    cards = []
    for metric, name in (("recall", "Recall"), ("rr", "MRR"), ("ndcg", "nDCG")):
        old, new = (report["means"][side][metric] for side in ("before", "after"))
        cards.append(f"<article>{name} @{k}<b>{new:.3f}</b>"
                     f"<small>{old:.3f} baseline · {new-old:+.3f} change</small></article>")

    def order(c):
        return (c["status"] not in ("down", "mixed"), c["after"]["recall"]-c["before"]["recall"], c["id"])

    required_filter = required_heading = ""
    if report.get("required_pairs"):
        required_heading = "<th>Missing required</th>"
        required_filter = ('<input name="filter" type="radio" id="required">'
                           f'<label for="required">Missing required ({report["missing_required"]})</label>')
    rows = []
    for case in sorted(report["cases"], key=order):
        status = case["status"]
        lost = bool(case["lost"])
        label = status if status != "flat" or not lost else "swap"
        cells = [f'<td>{escape(case["id"])}</td>', f"<td><b>{label}</b></td>"]
        for metric in ("recall", "rr", "ndcg"):
            old, new = (case[side][metric] for side in ("before", "after"))
            cells.append(f'<td class="num">{old:.3f} → {new:.3f}</td>')
        for key in ("lost", "gained"):
            docs = ", ".join(map(escape, case[key])) or "—"
            cells.append(f"<td>{docs}</td>")
        absent = case.get("missing_required", [])
        if required_heading:
            cells.append(f"<td>{', '.join(map(escape, absent)) or '—'}</td>")
        flag = "loss" if lost else "none"
        if not absent:
            flag += " covered"
        rows.append(f'<tr class="{status} {flag}">{"".join(cells)}</tr>')

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rankshift · Retrieval comparison</title><style>{STYLE}</style></head>
<body><header><strong>Rankshift</strong><span>Top {k} · Binary relevance</span></header>
{('<p>Synthetic example · API documentation search</p>' if report.get("demo") else "")}
<h1>Retrieval regressions in {failures} of {n} queries</h1>
<p>Each query has equal weight. Missing rankings count as misses.
The baseline omitted {missing['before']} queries and the candidate omitted {missing['after']}.</p>
<section>{''.join(cards)}</section>
<input name="filter" type="radio" id="all" checked><label for="all">All queries</label>
<input name="filter" type="radio" id="failed"><label for="failed">Regressions</label>
<input name="filter" type="radio" id="lost"><label for="lost">Lost evidence</label>
{required_filter}
<main><table><thead><tr><th>Query</th><th>Change</th><th>Recall</th><th>RR</th><th>nDCG</th>
<th>Lost</th><th>Gained</th>{required_heading}</tr></thead><tbody>{''.join(rows)}</tbody></table></main>
<small>Baseline → candidate. A mixed row gains on one metric and loses on another.
A swap replaces relevant documents without moving the scores. Values are rounded for display.
The report includes query and document IDs. Review them before sharing.</small>
<p><a href="https://github.com/TaimoorKhan10/Enterprise-RAG-Framework/tree/master/rankshift"
rel="noreferrer">Rankshift on GitHub</a> · Taimoor Khan</p>
</body></html>"""
