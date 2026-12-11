import base64
import html
import io
import json
import textwrap
import threading
import traceback
from collections import OrderedDict
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import matplotlib
matplotlib.use("Agg")     
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import main as cosimo

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "COSIMO_input_data"
if not DATA_PATH.exists():         
    DATA_PATH = BASE
RESULTS_PATH = BASE / "results"
NSIM = 100_000
MIN_AGE, MAX_AGE = 45, 99     

SEX_OPTIONS = {"Mężczyźni": 0, "Kobiety": 1}
SEX_TAGS = {"Mężczyźni": "mezczyzni", "Kobiety": "kobiety"}
SENS_OPTIONS = {
    "Nie (analiza podstawowa)": "no",
    "Dolne oszacowanie (lower)": "lower",
    "Górne oszacowanie (higher)": "higher",
}

COLORS = {
    "healthy": "#8fd19e", "adenoma": "#f2d16b", "preclin": "#f59e42",
    "crc": "#e4572e", "survivor": "#4c9be8",
    "crc_death": "#8b1e3f", "other_death": "#8d99ae",
}

# rozmiar wykresów w calach (dpi=100) - dopasowywany do ekranu w App.__init__
FIG_W, FIG_H = 9.0, 5.2


def new_fig():
    return Figure(figsize=(FIG_W, FIG_H), dpi=100, constrained_layout=True)


def colonoscopy_schedule(start, end, interval):
    return {age: cosimo.COLONOSCOPY for age in range(start, end + 1, interval)}


def run_simulation(sex_code, sens, screening=None):
    """screening: None (bez screeningu) albo krotka (start, end, interval)."""
    data = cosimo.choose_dataset(sens, sex_code, DATA_PATH)
    mort_scr, mort_sym = cosimo.crc_mortality(sex_code)
    init = cosimo.initial_state(sens, sex_code)
    scr = {}
    if screening is not None:
        schedule = colonoscopy_schedule(*screening)
        scr = cosimo.screening_parameters(len(data), schedule, first_age=MIN_AGE)
    M = cosimo.transition_matrices_45_to_100(data, mort_scr, mort_sym, **scr)
    prev = cosimo.markov_chain(init, M, start_age=45, end_age=100)
    df = cosimo.all_cum_prev(prev, nsim=NSIM)      # liczba osób na 100 000
    return df, mort_scr, mort_sym


def group_states(df):
    """Grupuje 32 stany modelu w kilka czytelnych kategorii."""
    g = {}
    g["healthy"] = df["nothing"] + df["dia_nothing"]
    g["adenoma"] = (df["non_advanced"] + df["dia_non_advanced"]
                    + df["advanced"] + df["dia_advanced"])
    g["preclin"] = df["preclinical"] + df["dia_preclinical"]
    clin_cols = [c for c in df.columns if c.startswith("clin_")]
    g["crc"] = df[clin_cols].sum(axis=1)
    g["survivor"] = df["survivor"]
    g["crc_death"] = df["crc_death"] + df["crc_death_preclin"]
    g["other_death"] = df["non_crc_death"]
    return g


# Wykresy
def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(textwrap.fill(title, 80), fontsize=13, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def fig_survival(ages, g, label, g0=None):
    def curves(gr):
        deaths = gr["crc_death"] + gr["other_death"]
        return ((NSIM - deaths) / NSIM * 100,
                (NSIM - gr["crc_death"]) / NSIM * 100,
                (gr["healthy"] + gr["adenoma"] + gr["preclin"]) / NSIM * 100)

    fig = new_fig()
    ax = fig.add_subplot(111)
    alive, crc_free, free_of_crc_dx = curves(g)

    ax.plot(ages, alive, lw=2.5, color="#1d3557", label="Przeżywalność ogólna")
    ax.plot(ages, crc_free, lw=2, ls="--", color=COLORS["crc_death"],
            label="Bez zgonu z powodu CRC (inne zgony traktowane jako przeżycie)")
    ax.plot(ages, free_of_crc_dx, lw=2, color=COLORS["healthy"],
            label="Żywi bez rozpoznanego raka jelita grubego")
    if g0 is not None:      # scenariusz bez screeningu - te same kolory, linie kropkowane
        for y, color in zip(curves(g0), ("#1d3557", COLORS["crc_death"], COLORS["healthy"])):
            ax.plot(ages, y, lw=1.6, ls=":", color=color)
    ax.set_ylim(0, 101)
    for a in (60, 70, 80):
        ax.axvline(a, color="grey", lw=0.6, ls=":")
    style_axes(ax, f"Przeżywalność kohorty 100 000 osób – {label}", "Wiek (lata)", "% kohorty")
    handles, labels = ax.get_legend_handles_labels()
    if g0 is not None:
        handles.append(Line2D([], [], color="grey", lw=1.6, ls=":"))
        labels.append("Linie kropkowane – ten sam wskaźnik bez screeningu")
    ax.legend(handles, labels, loc="lower left", frameon=False)
    return fig


def fig_deaths(ages, g, label, g0=None):
    fig = new_fig()
    ax1, ax2 = fig.subplots(1, 2)

    def share_of(gr):
        total = gr["crc_death"] + gr["other_death"]
        return np.where(total > 0, gr["crc_death"] / total * 100, 0)

    if g0 is not None:
        ax1.plot(ages, g0["crc_death"], lw=2, ls="--", color="#555555",
                 label="Zgony z powodu CRC – bez screeningu")
        ax2.plot(ages, share_of(g0), lw=2, ls="--", color="#555555", label="Bez screeningu")
    ax1.plot(ages, g["crc_death"], lw=2.5, color=COLORS["crc_death"],
             label="Zgony z powodu CRC" + (" – z kolonoskopią" if g0 is not None else ""))
    ax1.set_ylabel("Skumulowana liczba zgonów CRC / 100 tys.")
    style_axes(ax1, "Skumulowane zgony z powodu CRC", "Wiek (lata)", "Osoby na 100 000")
    ax1.legend(frameon=False)

    share = share_of(g)
    ax2.fill_between(ages, share, color=COLORS["crc_death"], alpha=0.3)
    ax2.plot(ages, share, lw=2.5, color=COLORS["crc_death"],
             label="Z kolonoskopią" if g0 is not None else None)
    style_axes(ax2, "Udział CRC wśród wszystkich zgonów", "Wiek (lata)", "% zgonów")
    if g0 is not None:
        ax2.legend(frameon=False)
    fig.suptitle(label, fontsize=10, color="grey")
    return fig


def fig_structure(ages, g, label):
    fig = new_fig()
    ax = fig.add_subplot(111)
    keys = ["healthy", "adenoma", "preclin", "crc", "survivor", "crc_death", "other_death"]
    names = ["Zdrowi (bez zmian)", "Gruczolaki (niezaawansowane/zaawansowane)",
             "Rak przedkliniczny", "Rak rozpoznany (do 10 lat)", "Osoby po CRC (>10 lat)",
             "Zgon z powodu CRC", "Zgon z innych przyczyn"]
    ax.stackplot(ages, *[g[k] / NSIM * 100 for k in keys],
                 labels=names, colors=[COLORS[k] for k in keys], alpha=0.95)
    ax.set_ylim(0, 100)
    ax.set_xlim(ages[0], ages[-1])
    style_axes(ax, f"Struktura kohorty w czasie – {label}", "Wiek (lata)", "% kohorty")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return fig


def fig_after_diagnosis(mort_scr, mort_sym, label):
    """Przeżycie swoiste dla CRC po rozpoznaniu: wykrycie w screeningu vs objawy."""
    fig = new_fig()
    ax = fig.add_subplot(111)
    years = np.arange(0, 11)
    s_scr = np.concatenate([[1], np.cumprod(1 - mort_scr)]) * 100
    s_sym = np.concatenate([[1], np.cumprod(1 - mort_sym)]) * 100
    ax.step(years, s_scr, where="post", lw=2.5, color=COLORS["survivor"],
            label="Rak wykryty w badaniu przesiewowym")
    ax.step(years, s_sym, where="post", lw=2.5, color=COLORS["crc_death"],
            label="Rak wykryty z powodu objawów")
    ax.fill_between(years, s_sym, s_scr, step="post", color="grey", alpha=0.15)
    ax.set_ylim(0, 101)
    ax.set_xticks(years)
    style_axes(ax, f"Przeżycie swoiste dla CRC po rozpoznaniu – {label}",
               "Lata od rozpoznania", "% przeżywających (bez zgonu z powodu CRC)")
    ax.annotate(f"10 lat: {s_scr[-1]:.1f}%", (10, s_scr[-1]), textcoords="offset points",
                xytext=(-70, 8), color=COLORS["survivor"], fontweight="bold")
    ax.annotate(f"10 lat: {s_sym[-1]:.1f}%", (10, s_sym[-1]), textcoords="offset points",
                xytext=(-70, -16), color=COLORS["crc_death"], fontweight="bold")
    ax.legend(loc="lower left", frameon=False)
    return fig



# Tabela podsumowująca
SUMMARY_COLS = ["Wiek", "Żywi [%]", "Zgony CRC /100 tys.", "Zgony inne /100 tys.",
                "Udział CRC w zgonach [%]", "Żyjący z CRC /100 tys."]
SUMMARY_COLS_SCR = SUMMARY_COLS + ["Zgony CRC bez screeningu /100 tys.", "Zapobiegnięte zgony CRC /100 tys."]


def summary_rows(ages, g, g0=None):
    rows = []
    for age in (50, 55, 60, 65, 70, 75, 80, 90, 100):
        i = age - 46
        if not 0 <= i < len(ages):
            continue
        crc, oth = g["crc_death"].iloc[i], g["other_death"].iloc[i]
        alive = (NSIM - crc - oth) / NSIM * 100
        share = crc / (crc + oth) * 100 if crc + oth > 0 else 0
        living_crc = g["crc"].iloc[i] + g["preclin"].iloc[i]
        row = [age, f"{alive:.1f}", f"{crc:.0f}", f"{oth:.0f}", f"{share:.1f}", f"{living_crc:.0f}"]
        if g0 is not None:
            crc0 = g0["crc_death"].iloc[i]
            row += [f"{crc0:.0f}", f"{crc0 - crc:.0f}"]
        rows.append(row)
    return rows



# Obliczenia + cache (każda kombinacja liczona raz)
SLUGS = ["przezywalnosc", "zgony", "struktura", "po_rozpoznaniu"]
SENS_CODES = set(SENS_OPTIONS.values())
MAX_CACHE = 30                    # tyle ostatnich kombinacji trzymamy w pamięci
_cache = OrderedDict()
_baseline_cache = {}              # scenariusz bez screeningu: (płeć, wrażliwość) -> (df, g)
_lock = threading.Lock()          # matplotlib nie jest w pełni thread-safe


def parse_screening(q):
    """Odczytuje i waliduje parametry kolonoskopii z zapytania. Zwraca None albo (start, koniec, interwał)."""
    if q.get("scr", ["0"])[0] != "1":
        return None
    try:
        start, end, interval = (int(q.get(k, [""])[0]) for k in ("start", "end", "interval"))
    except ValueError:
        raise ValueError("Wiek i interwał muszą być liczbami całkowitymi.")
    if not (MIN_AGE <= start <= MAX_AGE and MIN_AGE <= end <= MAX_AGE):
        raise ValueError(f"Wiek kolonoskopii musi mieścić się w przedziale {MIN_AGE}–{MAX_AGE} lat.")
    if end < start:
        raise ValueError("Wiek ostatniej kolonoskopii nie może być mniejszy niż pierwszej.")
    if interval < 1:
        raise ValueError("Interwał musi wynosić co najmniej 1 rok.")
    ages = range(start, end + 1, interval)
    # normalizacja: faktyczny wiek ostatniego badania (dzięki temu np. 50-72 co 4 = 50-70 co 4)
    return ages[0], ages[-1], (interval if len(ages) > 1 else 1)


def screening_text(screening):
    start, end, interval = screening
    if start == end:
        return f"kolonoskopia w wieku {start}"
    return f"kolonoskopia {start}–{end} co {interval} l."


def _baseline(sex_code, sens):
    """Wywoływane tylko z compute() (pod blokadą)."""
    key = (sex_code, sens)
    if key not in _baseline_cache:
        df, _, _ = run_simulation(sex_code, sens)
        _baseline_cache[key] = (df, group_states(df))
    return _baseline_cache[key]


def compute(sex_code, sens, screening=None):
    key = (sex_code, sens, screening)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        sex_label = next(k for k, v in SEX_OPTIONS.items() if v == sex_code)
        sens_label = next(k for k, v in SENS_OPTIONS.items() if v == sens)
        sens_short = "analiza podstawowa" if sens == "no" else sens_label.split(" (")[0].lower()
        label_base = f"{sex_label}, wrażliwość: {sens_short}"
        label = label_base + (f", {screening_text(screening)}" if screening else "")

        df, mort_scr, mort_sym = run_simulation(sex_code, sens, screening)
        ages = np.arange(46, 46 + len(df))
        g = group_states(df)
        g0 = _baseline(sex_code, sens)[1] if screening else None
        figs = [fig_survival(ages, g, label, g0), fig_deaths(ages, g, label, g0),
                fig_structure(ages, g, label),
                fig_after_diagnosis(mort_scr, mort_sym, label_base)]   # nie zależy od screeningu
        pngs = {}
        for slug, fig in zip(SLUGS, figs):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100)
            pngs[slug] = base64.b64encode(buf.getvalue()).decode("ascii")
        if screening:
            tag = (f"{SEX_TAGS[sex_label]}_{sens}_kolonoskopia_"
                   f"{screening[0]}-{screening[1]}_co{screening[2]}")
        else:
            tag = f"{SEX_TAGS[sex_label]}_{sens}_bez_screeningu"
        res = {"label": label, "df": df, "figs": dict(zip(SLUGS, figs)), "pngs": pngs,
               "table": {"columns": SUMMARY_COLS_SCR if screening else SUMMARY_COLS,
                         "rows": summary_rows(ages, g, g0)},
               "tag": tag}
        _cache[key] = res
        while len(_cache) > MAX_CACHE:
            _cache.popitem(last=False)
        return res


# Strona
PAGE_TEMPLATE = r"""<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>COSIMO – symulacja przeżywalności</title>
<style>
  :root { --bg:#f5f6f8; --card:#fff; --ink:#1d2433; --muted:#5b6475; --line:#dde1e8; --accent:#1d3557; --err:#b00020; --ok:#1b5e20; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }
  header { background:var(--card); border-bottom:1px solid var(--line); padding:14px 24px; }
  h1 { font-size:20px; margin:0 0 10px; }
  .controls { display:flex; flex-wrap:wrap; gap:14px 22px; align-items:center; }
  label { display:flex; gap:8px; align-items:center; color:var(--muted); }
  select { font:inherit; padding:6px 10px; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--ink); }
  .btn { font:inherit; text-decoration:none; padding:6px 12px; border-radius:6px; border:1px solid var(--accent); color:var(--accent); background:#fff; }
  .btn:hover { background:var(--accent); color:#fff; }
  button.btn { cursor:pointer; }
  button.btn:disabled { opacity:.5; cursor:default; background:#fff; color:var(--accent); }
  input[type=number] { font:inherit; width:72px; padding:6px 8px; border:1px solid var(--line); border-radius:6px; color:var(--ink); }
  #scrbox { display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; }
  nav { display:flex; flex-wrap:wrap; gap:4px; padding:12px 24px 0; }
  nav button { font:inherit; padding:8px 14px; border:1px solid var(--line); border-bottom:none; border-radius:8px 8px 0 0; background:#eceef2; color:var(--muted); cursor:pointer; }
  nav button.active { background:var(--card); color:var(--ink); font-weight:600; }
  main { margin:0 24px 24px; background:var(--card); border:1px solid var(--line); border-radius:0 8px 8px 8px; padding:16px; min-height:300px; }
  #status { color:var(--ok); margin-bottom:10px; }
  #status.err { color:var(--err); font-weight:600; }
  #view img { max-width:100%; height:auto; display:block; margin:0 auto; }
  table { border-collapse:collapse; width:100%; max-width:900px; }
  th, td { border-bottom:1px solid var(--line); padding:8px 10px; text-align:center; }
  th { background:#eceef2; font-weight:600; }
  .note { color:var(--muted); margin-top:18px; max-width:900px; }
  .note li { margin:4px 0; }
</style>
</head>
<body>
<header>
  <h1>COSIMO – symulacja przeżywalności</h1>
  <div class="controls">
    <label>Płeć <select id="sex">%%SEX%%</select></label>
    <label>Analiza wrażliwości <select id="sens">%%SENS%%</select></label>
    <label>Screening <select id="scr"><option value="0">Bez screeningu</option><option value="1">Kolonoskopia</option></select></label>
    <span id="scrbox">
      <label>od wieku <input id="start" type="number" min="45" max="99" value="50"></label>
      <label>do wieku <input id="end" type="number" min="45" max="99" value="70"></label>
      <label>co <input id="interval" type="number" min="1" max="55" value="10"> lat</label>
      <button id="run" class="btn" type="button">Przelicz</button>
    </span>
    <a id="csv" class="btn" href="#">Pobierz wyniki (CSV)</a>
    <a id="png" class="btn" href="#">Pobierz wykres (PNG)</a>
  </div>
</header>
<nav id="tabs"></nav>
<main>
  <div id="status"></div>
  <div id="view"></div>
</main>
<script>
const TABS = [["przezywalnosc","Przeżywalność"],["zgony","Zgony"],["struktura","Struktura kohorty"],
              ["po_rozpoznaniu","Przeżycie po rozpoznaniu"],["podsumowanie","Podsumowanie"]];
const NOTES = [
  "„Żywi” – odsetek kohorty, która dożyła danego wieku (zgony CRC + inne).",
  "„Udział CRC w zgonach” – jaka część wszystkich zgonów do danego wieku wynika z raka jelita grubego.",
  "„Żyjący z CRC” – osoby z rakiem przedklinicznym lub rozpoznanym (do 10 lat od rozpoznania).",
  "Zakładka „Przeżycie po rozpoznaniu” porównuje rokowanie przy wykryciu w screeningu i z objawów.",
  "Wartości na 100 000 osób w kohorcie startującej w wieku 45 lat.",
  "Przy włączonej kolonoskopii wykresy „Przeżywalność” i „Zgony” oraz tabela pokazują dla porównania scenariusz bez screeningu (linie kropkowane / przerywane, dodatkowe kolumny).",
  "Model zakłada 100% uczestnictwa w każdej kolonoskopii, więc efekt screeningu może być zawyżony w porównaniu z praktyką."
];
const $ = id => document.getElementById(id);
let current = "przezywalnosc";
let data = null;

const enc = encodeURIComponent;
const qs = () => {
  let s = "sex=" + enc($("sex").value) + "&sens=" + enc($("sens").value) + "&scr=" + $("scr").value;
  if ($("scr").value === "1")
    s += "&start=" + enc($("start").value) + "&end=" + enc($("end").value) + "&interval=" + enc($("interval").value);
  return s;
};
let lastQs = qs();     // parametry ostatnio policzonego wyniku (do pobierania plików)

function renderTabs() {
  const nav = $("tabs");
  nav.textContent = "";
  TABS.forEach(([slug, title]) => {
    const b = document.createElement("button");
    b.textContent = title;
    if (slug === current) b.className = "active";
    b.onclick = () => { current = slug; render(); };
    nav.appendChild(b);
  });
}

function render() {
  renderTabs();
  const view = $("view");
  view.textContent = "";
  const isChart = current !== "podsumowanie";
  $("png").style.display = isChart ? "" : "none";
  $("png").href = "/download/chart/" + current + ".png?" + lastQs;
  if (!data) return;
  if (isChart) {
    const img = new Image();
    img.alt = current;
    img.src = "data:image/png;base64," + data.charts[current];
    view.appendChild(img);
    return;
  }
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  data.table.columns.forEach(c => { const th = document.createElement("th"); th.textContent = c; head.appendChild(th); });
  const body = table.createTBody();
  data.table.rows.forEach(r => {
    const tr = body.insertRow();
    r.forEach(v => { tr.insertCell().textContent = v; });
  });
  view.appendChild(table);
  const note = document.createElement("div");
  note.className = "note";
  const ul = document.createElement("ul");
  NOTES.forEach(t => { const li = document.createElement("li"); li.textContent = t; ul.appendChild(li); });
  note.appendChild(document.createTextNode("Jak czytać wyniki:"));
  note.appendChild(ul);
  view.appendChild(note);
}

async function load() {
  const status = $("status");
  status.className = "";
  status.textContent = "Liczenie…";
  lastQs = qs();
  $("csv").href = "/download/results.csv?" + lastQs;
  try {
    const r = await fetch("/api/result?" + lastQs);
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    data = j;
    status.textContent = j.label;
  } catch (e) {
    data = null;
    status.className = "err";
    status.textContent = "Błąd: " + e.message;
  }
  render();
}

function toggleScr() {
  const on = $("scr").value === "1";
  ["start", "end", "interval", "run"].forEach(id => { $(id).disabled = !on; });
  $("scrbox").style.opacity = on ? "1" : "0.5";
}

$("sex").onchange = load;
$("sens").onchange = load;
$("scr").onchange = () => { toggleScr(); load(); };
$("run").onclick = load;
["start", "end", "interval"].forEach(id =>
  $(id).addEventListener("keydown", e => { if (e.key === "Enter") load(); }));
toggleScr();
load();
</script>
</body>
</html>
"""


def _options(mapping, value_of):
    return "".join(f'<option value="{html.escape(str(value_of(k, v)))}">{html.escape(k)}</option>'
                   for k, v in mapping.items())


PAGE = (PAGE_TEMPLATE
        .replace("%%SEX%%", _options(SEX_OPTIONS, lambda k, v: v))
        .replace("%%SENS%%", _options(SENS_OPTIONS, lambda k, v: v)))


# Serwer
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):      # cisza w konsoli
        pass

    def _send(self, code, ctype, body, extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, "application/json; charset=utf-8", json.dumps(obj))

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        if path == "/":
            return self._send(200, "text/html; charset=utf-8", PAGE)
        known = path in ("/api/result", "/download/results.csv") or \
            (path.startswith("/download/chart/") and path.endswith(".png"))
        if not known:
            return self._send(404, "text/plain; charset=utf-8", "Nie znaleziono.")

        q = parse_qs(url.query)
        sex, sens = q.get("sex", [""])[0], q.get("sens", [""])[0]
        if sex not in ("0", "1") or sens not in SENS_CODES:
            return self._json(400, {"error": "Nieprawidłowe parametry (sex / sens)."})
        try:
            screening = parse_screening(q)
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        try:
            res = compute(int(sex), sens, screening)
            if path == "/api/result":
                return self._json(200, {"label": res["label"], "charts": res["pngs"], "table": res["table"]})
            if path == "/download/results.csv":
                with _lock:
                    csv = res["df"].to_csv(sep=";", index=False)
                return self._send(200, "text/csv; charset=utf-8", csv, {
                    "Content-Disposition": f'attachment; filename="results_{res["tag"]}.csv"'})
            slug = path[len("/download/chart/"):-len(".png")]
            if slug not in SLUGS:
                return self._send(404, "text/plain; charset=utf-8", "Nie znaleziono wykresu.")
            with _lock:
                buf = io.BytesIO()
                res["figs"][slug].savefig(buf, format="png", dpi=200)
            return self._send(200, "image/png", buf.getvalue(), {
                "Content-Disposition": f'attachment; filename="wykres_{slug}_{res["tag"]}.png"'})
        except FileNotFoundError as e:
            self._json(500, {"error": f"Nie znaleziono pliku z danymi: {e}"})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": str(e)})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)     # port wybiera system
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"COSIMO działa pod adresem: {url}")
    print(f"Folder z danymi: {DATA_PATH}")
    print("Zakończenie: Ctrl+C")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
