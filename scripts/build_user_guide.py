"""Build docs/AlphaGo_4.0_User_Guide.pdf from the text below and the screenshots in docs/user-guide/.

Run:  .venv\\Scripts\\python.exe scripts\\build_user_guide.py      (needs: pip install reportlab)
Screenshots of the 4.0 pages were taken from the app running on an empty profile, so they show no invented data.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "user-guide"
OUT = ROOT / "docs" / "AlphaGo_4.0_User_Guide.pdf"
W, H = A4
FRAME_W = W - 4 * cm
MAX_IMG_H = 15.5 * cm

ss = getSampleStyleSheet()
ACCENT = colors.HexColor("#5b3fd6")
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=30, leading=36, textColor=ACCENT, alignment=TA_CENTER)
SUB = ParagraphStyle("s", parent=ss["Normal"], fontSize=13, leading=18, alignment=TA_CENTER, textColor=colors.grey)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=ACCENT, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#333366"), spaceBefore=10)
BODY = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10.5, leading=15)
NOTE = ParagraphStyle("n", parent=BODY, backColor=colors.HexColor("#f1eefc"), borderPadding=6, leftIndent=4,
                      rightIndent=4, spaceBefore=6, spaceAfter=10)
CAP = ParagraphStyle("c", parent=BODY, fontSize=8.5, textColor=colors.grey, alignment=TA_CENTER)


def p(text: str, style=BODY) -> Paragraph:
    return Paragraph(text, style)


def bullets(items: list[str]) -> ListFlowable:
    return ListFlowable([ListItem(p(i), leftIndent=12) for i in items], bulletType="bullet", start="•",
                        leftIndent=14)


def steps(items: list[str]) -> ListFlowable:
    return ListFlowable([ListItem(p(i), leftIndent=14) for i in items], bulletType="1", leftIndent=16)


def shot(name: str, caption: str, crop_h: int | None = 1100) -> list:
    path = SHOTS / name
    if not path.exists():
        return [p(f"<i>(screenshot {name} not found)</i>", CAP)]
    from PIL import Image as PILImage
    img = PILImage.open(path)
    if crop_h and img.height > crop_h:
        img = img.crop((0, 0, img.width, crop_h))
    tmp = SHOTS / ".tmp"
    tmp.mkdir(exist_ok=True)
    cropped = tmp / name.replace("/", "_")
    img.save(cropped)
    iw, ih = ImageReader(str(cropped)).getSize()
    scale = min(FRAME_W / iw, MAX_IMG_H / ih)
    im = Image(str(cropped), iw * scale, ih * scale)
    return [KeepTogether([im, Spacer(1, 3), p(caption, CAP)]), Spacer(1, 8)]


def table(rows: list[list[str]], widths: list[float]) -> Table:
    t = Table([[p(c) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e4fb")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9c3ea")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def footer(canvas, doc) -> None:  # noqa: ANN001
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "AlphaGo 4.0 — User Guide")
    canvas.drawRightString(W - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


PAGES = [
    ("command.png", "Research Command Center", "/command",
     "Your daily starting point. The first tile is the number AlphaGo 4.0 is built to raise: <b>unique "
     "submission-ready alphas per 1,000 simulations</b> over the last 30 days, with a 90% interval and a "
     "small-sample warning. Next to it: pass rate, self- and production-correlation pass rates and the duplicate "
     "rate. Below: Autopilot state with Pause / Resume / Emergency stop, metadata freshness, per-generator results "
     "and the research activity log (why each step was taken, what was expected, what happened, what is next).",
     ["A value reads <b>unknown</b> until there is data — it is never estimated.",
      "Emergency stop halts the Autopilot and removes every queued simulation; simulations already running on BRAIN "
      "finish. Nothing is ever submitted."]),
    ("ideation.png", "Hypothesis Studio", "/ideation",
     "Start from an economic idea instead of an expression. Pick a mode (EXPLORE new ground, EXPLOIT what works, "
     "RECOMBINE two mechanisms, SIMPLIFY, DECORRELATE away from crowded families), optionally a dataset and your own "
     "idea, then <b>Generate with AI</b> — or type a hypothesis and <b>Save my hypothesis</b>. Each card states the "
     "mechanism, which stocks go long and short, the horizon and what would falsify it. Unknown fields and invalid "
     "expressions the AI proposes are flagged and not used.",
     ["Double-click a hypothesis to read it and create candidates: they wait for your approval on Generator "
      "Dashboard → <b>Pending approval</b> unless you choose <i>Create and queue simulations</i>.",
      "<b>Update status from evidence</b> moves hypotheses to supported / refuted / inconclusive from your simulation "
      "results only."]),
    ("fields.png", "Field Intelligence", "/fields",
     "Which data fields deserve a simulation. Each score shows its parts and their sources: <b>novelty</b> and "
     "<b>quality</b> from BRAIN's own field metadata (alpha count, coverage), <b>success</b> from your simulations "
     "with that field, <b>relevance</b> from word overlap with a hypothesis you type. Parts that are unknown are left "
     "out of the score rather than guessed.",
     ["Sync the scope's catalogue first (Dataset Intelligence → Sync), otherwise the table is empty."]),
    ("generators.png", "Generator Dashboard", "/generators",
     "Every generator arm on one scoreboard (unique ready per 1,000 sims, with intervals), the allocation decisions "
     "the bandit made and why, and a form that runs the unified pipeline: choose scope, research move, generators and "
     "a count, then generate for approval or straight into the queue.",
     ["Until an arm has enough simulations (30 by default) your static 3.1 mix is used, with a 10% exploration floor "
      "and a 60% cap.",
      "<b>Pending approval</b> (bottom of the page) lists every candidate made by Hypothesis Studio, this page and "
      "Evolution Lab: tick them and click <i>Approve &amp; queue selected</i>, or <i>Reject selected</i>."]),
    ("evolution.png", "Evolution Lab", "/evolution",
     "Your library as a multi-objective frontier: high Sharpe and Fitness, low turnover, few operators and low "
     "self-correlation. Rank 1 is the frontier — no other alpha is better on every objective. <b>Breed</b> asks the "
     "mutation, crossover and evolution generators for offspring of your strong alphas.",
     ["The corr column is BRAIN's self-correlation when the check ran, otherwise the local PnL estimate (marked "
      "<i>estimate</i>), otherwise blank."]),
    ("tpe.png", "Parameter Search Lab", "/tpe",
     "Search the parameters of one template with a Tree-structured Parzen Estimator. Write a template with "
     "<font face='Courier'>{placeholders}</font>, list the values to try (JSON), set a budget and the objective. The "
     "last years of PnL are held out and never optimised on; the search stops when it stalls.",
     ["Double-click a search to see every trial with its parameters and result.",
      "In an offline benchmark the sampler needed about half as many evaluations as random search; real BRAIN "
      "searches will differ."]),
    ("repair.png", "Repair &amp; Decorrelation", "/repair",
     "Enter an alpha id. <b>Diagnose</b> lists each failing check with its gap and likely cause (marked measured, "
     "modelled or assumed), the ranked repairs with your own success record, and the repair history of the lineage. "
     "<b>Correlation profile</b> tells self-correlation and production-correlation problems apart and suggests "
     "strategies; <b>Decorrelate</b> runs a bounded job that only counts a child as a success if its measured "
     "correlation fell and its quality held.",
     ["Repairs that already failed in this lineage are only retried with new evidence."]),
    ("certify.png", "Certification", "/certify",
     "Strong and ready alphas, with three blocks kept apart: BRAIN's official checks, your own targets and robustness "
     "evidence. A check that is missing, pending or errored is <b>never</b> counted as a pass. Run free evidence (PnL "
     "train / validation / test split, yearly stability) or simulated neighbour tests, then store a snapshot.",
     ["States: blocked, incomplete, official only, certified. Submitting stays your decision, made on BRAIN or on the "
      "Alphas page with confirmation."]),
    ("memory.png", "Research Memory", "/memory",
     "Everything learned, failures included: search by text, field, dataset, generator, verdict and Sharpe; click a "
     "row to see its lineage; read the lessons (datasets that worked, checks that keep failing, repairs that worked); "
     "export a versioned archive.",
     ["The export leaves out BRAIN's raw payloads and contains no credentials."]),
    ("prompts.png", "Prompt Lab", "/prompts",
     "Pick a prompt to see its versions. Add test cases (variables and expectations such as min_items, max_ops, "
     "must_mention), run a version, compare two versions A/B on the same cases, and roll back to an older version "
     "(recorded as a new version, so nothing is lost). Export the prompt library as Markdown.",
     ["Scores measure output shape and validity only. Whether a prompt version finds better alphas is judged by the "
      "simulated outcomes of its ideas."]),
    ("platform.png", "BRAIN Platform", "/platform",
     "What the app knows about BRAIN and where each fact came from: metadata freshness (live, cached, built-in or "
     "unknown), official limits observed in your own check results, and the log of AI decisions with prompt version "
     "and model for traceability.", []),
]


def build() -> None:
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=2 * cm, title="AlphaGo 4.0 User Guide", author="AlphaGo")
    s: list = [Spacer(1, 5 * cm), p("AlphaGo 4.0", TITLE), Spacer(1, 6),
               p("User guide — the WorldQuant BRAIN research platform", SUB), Spacer(1, 2 * cm),
               p("Upgrade of AlphaGo 3.1. All 3.1 features remain; this guide covers what is new and how to use it "
                 "day to day.", SUB), PageBreak()]

    s += [p("Contents", H1), steps(["Before you start: safety and honesty rules", "Install, upgrade and first run",
                                    "A typical research day", *[f"{t} ({r})" for _, t, r, _, _ in PAGES],
                                    "Alpha Autopilot 2.0", "Your 3.1 pages", "Troubleshooting", "Glossary"]),
          PageBreak()]

    s += [p("1. Before you start: safety and honesty rules", H1),
          bullets(["<b>AlphaGo never submits an alpha by itself.</b> Every submission is yours, confirmed in a dialog.",
                   "<b>Missing is not passing.</b> A check BRAIN has not answered, or answered with an error, is shown "
                   "as pending or unavailable — never as a pass.",
                   "<b>Unknown stays unknown.</b> Numbers are shown only when they come from BRAIN or from your own "
                   "stored results; otherwise the app says <i>unknown</i>.",
                   "<b>Your secrets stay in Windows Credential Manager.</b> They are not written to settings, logs, "
                   "traces or exports.",
                   "<b>Every AI decision is traceable</b> (BRAIN Platform → AI decisions), with prompt version and "
                   "model."]),
          p("2. Install, upgrade and first run", H1),
          steps(["Double-click <b>AlphaGo.bat</b>. The first time it creates <font face='Courier'>.venv</font> and "
                 "installs the app; later it just starts it.",
                 "Upgrading from 3.1: your database is <b>backed up automatically</b> to "
                 "<font face='Courier'>%APPDATA%\\AlphaGo\\backups</font>, then migrated by adding tables and columns "
                 "only. Your alphas, history and settings are kept.",
                 "<b>Sync with BRAIN</b>: sign in, then sync operators, your alphas and the data fields of the markets "
                 "you research.",
                 "<b>LLM Integration</b>: add an API key for Gemini, Claude, OpenAI or use a local Ollama model.",
                 "Open the <b>Command Center</b>."]),
          *shot("01-sync.png", "Sync with BRAIN (3.1 page, unchanged)"),
          p("3. A typical research day", H1),
          steps(["Command Center: check the headline KPI and the activity log of the last run.",
                 "Hypothesis Studio: generate or write 2–3 hypotheses; create candidates for the best one.",
                 "Generator Dashboard → Pending approval: approve the candidates you want simulated.",
                 "Alpha Autopilot: run Assisted batches within your limits (or Full, with an approval gate).",
                 "Repair &amp; Decorrelation: diagnose near misses; start a repair or decorrelation job.",
                 "Certification: gather robustness evidence for strong alphas; submit the certified ones yourself.",
                 "Research Memory: read the lessons; export the archive weekly."]),
          PageBreak()]

    for i, (img, title, route, intro, tips) in enumerate(PAGES, start=4):
        block = [p(f"{i}. {title}  <font size=9 color='grey'>{route}</font>", H1), p(intro)]
        if tips:
            block.append(bullets(tips))
        s += block + [Spacer(1, 6)] + shot(f"v4/{img}", f"{title} — screenshot from an empty profile (no data yet)",
                                         crop_h=1800 if img == "generators.png" else 1100)
        s.append(PageBreak())

    n = 4 + len(PAGES)
    s += [p(f"{n}. Alpha Autopilot 2.0", H1),
          p("The Autopilot page keeps its 3.1 layout and gains the 4.0 controls:"),
          table([["Control", "What it does"],
                 ["Manual / Assisted / Full", "Manual: nothing runs by itself. Assisted: every batch waits for your "
                  "approval. Full: batches run without review, within the daily cap."],
                 ["Pause / Resume", "Pause finishes the step in progress, then waits. Queued simulations keep running."],
                 ["Emergency stop", "Stops the run and removes every queued simulation (all sources). Simulations "
                  "already running on BRAIN finish."],
                 ["Time limit", "Stops the run after N minutes (0 = no limit)."],
                 ["Approval gate", "In Full mode, a batch larger than this waits for your approval (0 = off)."],
                 ["Allowed moves", "Research moves the Autopilot may pick: EXPLORE, EXPLOIT, RECOMBINE, SIMPLIFY, "
                  "DECORRELATE, REPAIR."],
                 ["Allowed generators / adaptive allocation", "Which generator arms it may use, and whether the bandit "
                  "shifts the mix toward arms that produce unique ready alphas."]],
                [5 * cm, FRAME_W - 5 * cm]),
          Spacer(1, 8), p("Every batch is written to the activity log with why, expected result, outcome and next "
                          "step. The Autopilot never submits.", NOTE),
          *shot("v4/autopilot.png", "Alpha Autopilot (top of the page; the 4.0 controls are in the AI batches card "
                                    "further down)"),
          PageBreak()]

    s += [p(f"{n + 1}. Your 3.1 pages", H1),
          p("Everything from 3.1 is still there: Dashboard, Simulation Matrix, Dataset Intelligence, Genius AI, "
            "Osmosis, Power Pool, Out of Sample, BRAIN Themes, Python Alphas, Alpha Quality Project, SPC Lab, Super "
            "Alphas, Tasks, Alphas, Research History, Analytics, Quota Planner, Health, Audit Log, LLM Integration and "
            "Sync with BRAIN. See USER_GUIDE.md for their step-by-step guide."),
          *shot("03-dashboard.png", "Dashboard (3.1)"),
          *shot("10-alphas.png", "Alphas (3.1) — submit with confirmation"),
          PageBreak()]

    s += [p(f"{n + 2}. Troubleshooting", H1),
          table([["Symptom", "What to do"],
                 ["A KPI says unknown", "No simulations in the period yet — run batches first."],
                 ["Field Intelligence is empty", "Sync the scope's data fields (Dataset Intelligence → Sync)."],
                 ["Generate with AI fails", "Set up a provider on LLM Integration; the error names the cause."],
                 ["Certification shows incomplete", "BRAIN's /check has not passed yet; run Check on the Alphas page."],
                 ["Something went wrong after the upgrade",
                  "Close the app and copy the backup from %APPDATA%\\AlphaGo\\backups over alphago.db."]],
                [6 * cm, FRAME_W - 6 * cm]),
          p(f"{n + 3}. Glossary", H1),
          table([["Term", "Meaning"],
                 ["Unique ready per 1,000 sims", "Distinct lineages that reached submission-ready, per 1,000 "
                  "simulations sent — the headline KPI."],
                 ["Generator arm", "One way of making candidates (LLM, template, mutation, crossover, grammar, ...)."],
                 ["Research move", "The intent of a batch: explore, exploit, recombine, simplify, decorrelate, repair."],
                 ["Pareto frontier", "Alphas no other alpha beats on every objective at once."],
                 ["TPE", "Tree-structured Parzen Estimator: a sampler that proposes parameters similar to the best "
                  "ones found so far."],
                 ["Held-out test split", "The last years of PnL, never used to choose parameters."]],
                [5 * cm, FRAME_W - 5 * cm])]
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    for f in (SHOTS / ".tmp").glob("*"):
        f.unlink()
    (SHOTS / ".tmp").rmdir()
    print(OUT)


if __name__ == "__main__":
    build()
