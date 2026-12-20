"""HTML snippet helpers for the Insurance AI Assistant (Streamlit 1.40).

Render every helper with  st.markdown(html, unsafe_allow_html=True).
Styles live in theme.css (classes prefixed "ia-"); inject it once at startup.

Each helper returns ONE line of HTML with no blank lines or leading spaces:
Streamlit's markdown parser turns indented lines into code blocks and splits
HTML at blank lines, which silently breaks a snippet.

Icons are inline SVG (Lucide-style paths, ISC licence), so nothing is fetched.
"""
from html import escape

ICONS = {
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8M16 17H8M10 9H8"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
    "book": '<path d="M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z"/>',
    "trend": '<path d="M22 7l-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "shield_check": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>',
    "shield_x": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M14.5 9.5l-5 5M9.5 9.5l5 5"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
    "x": '<path d="M18 6L6 18M6 6l12 12"/>',
    "minus": '<path d="M5 12h14"/>',
    "loader": '<path d="M21 12a9 9 0 1 1-6.22-8.56"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M17 8l-5-5-5 5M12 3v12"/>',
    "route": '<circle cx="6" cy="19" r="3"/><path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15"/><circle cx="18" cy="5" r="3"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="M21 21l-4.3-4.3"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "eye_off": '<path d="M9.9 9.9a3 3 0 1 0 4.2 4.2M10.7 5.1A10.4 10.4 0 0 1 12 5c7 0 10 7 10 7a13 13 0 0 1-1.7 2.7M6.6 6.6A13.5 13.5 0 0 0 2 12s3 7 10 7a9.7 9.7 0 0 0 5.4-1.6M2 2l20 20"/>',
    "handover": '<path d="M15 10l5 5-5 5"/><path d="M4 4v7a4 4 0 0 0 4 4h12"/>',
    "alert": '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "arrow_up": '<path d="M12 19V5M5 12l7-7 7 7"/>',
    "arrow_right": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "users": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.7-4 3-9 3s-9-1.3-9-3M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/>',
    "external": '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6M15 3h6v6M10 14L21 3"/>',
    "chevron_down": '<path d="M6 9l6 6 6-6"/>',
    "chevron_up": '<path d="M18 15l-6-6-6 6"/>',
    "refresh": '<path d="M3 12a9 9 0 0 1 15-6.7L21 8M21 3v5h-5M21 12a9 9 0 0 1-15 6.7L3 16M3 21v-5h5"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "layers": '<path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5M2 12l10 5 10-5"/>',
    "sparkle": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M5.6 5.6l2.8 2.8M15.6 15.6l2.8 2.8M5.6 18.4l2.8-2.8M15.6 8.4l2.8-2.8"/>',
    "key": '<circle cx="7.5" cy="15.5" r="5.5"/><path d="M21 2l-9.6 9.6M15.5 7.5l3 3L22 7l-3-3"/>',
}

# Material Symbols names for native widgets (st.button icon=, st.status label, avatars)
MATERIAL = {
    "file": ":material/description:", "globe": ":material/public:", "book": ":material/menu_book:",
    "trend": ":material/trending_up:", "shield_x": ":material/gpp_bad:", "shield_check": ":material/verified_user:",
    "upload": ":material/upload:", "route": ":material/alt_route:", "eye_off": ":material/visibility_off:",
    "handover": ":material/subdirectory_arrow_right:", "alert": ":material/warning:", "users": ":material/group:",
}


def icon(name, size=16, stroke=1.8):
    return (f'<svg class="ia-ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{ICONS[name]}</svg>')


ROUTES = {
    "documents": ("Documents", "file"),
    "web": ("Web search", "globe"),
    "general": ("General knowledge", "book"),
    "trends": ("Insurance trends", "trend"),
    "blocked": ("Blocked by guardrail", "shield_x"),
}


# ---------- Route ----------
def route_badge(route, tried=False):
    label, ic = ROUTES[route]
    cls = f"ia-badge ia-badge--{route}" + (" ia-badge--tried" if tried else "")
    state = '<span class="ia-badge__state">tried</span>' if tried else ""
    return f'<span class="{cls}">{icon(ic, 14, 2)}<span>{label}</span>{state}</span>'


def route_header(route, reason):
    return (f'<div class="ia-route">{route_badge(route)}'
            f'<span class="ia-route__reason"><b>Router:</b> {escape(reason)}</span></div>')


# ---------- Step timeline ----------
_STEP_MARK = {"done": "check", "running": "loader", "blocked": "x", "skipped": "minus", "fallback": "handover"}


def step(state, title, detail="", time="", last=False):
    """state: done | running | pending | skipped | blocked | fallback. detail may hold <b>."""
    mark = icon(_STEP_MARK[state], 13, 2.6) if state in _STEP_MARK else ""
    cls = f"ia-step ia-step--{state}" + (" ia-step--last" if last else "")
    t = f'<span class="ia-step__time">{escape(time)}</span>' if time else ""
    d = f'<div class="ia-step__detail">{detail}</div>' if detail else ""
    return (f'<div class="{cls}"><span class="ia-step__mark">{mark}</span><div class="ia-step__body">'
            f'<div class="ia-step__title">{escape(title)}</div>{d}</div>{t}</div>')


def timeline(steps):
    """steps: list of dicts with state, title, detail, time. Re-render the whole list into ONE
    st.empty() placeholder as each step finishes so the connector line stays continuous."""
    n = len(steps)
    return '<div class="ia-timeline">' + "".join(
        step(s["state"], s["title"], s.get("detail", ""), s.get("time", ""), last=i == n - 1)
        for i, s in enumerate(steps)) + "</div>"


# ---------- Sources ----------
_FOUND = {"both": ("Meaning + keywords", "layers"), "meaning": ("By meaning", "sparkle"), "keywords": ("By keywords", "search")}


def found_tag(kind):
    label, ic = _FOUND[kind]
    extra = " ia-found--both" if kind == "both" else ""
    return f'<span class="ia-found{extra}">{icon(ic, 12, 2)}{label}</span>'


def source_card(kind, title, meta, snippet, found=None, url=None):
    """kind: pdf | web. meta: 'p. 4' or a domain."""
    tile = f'<span class="ia-src__tile ia-src__tile--{kind}">{icon("file" if kind == "pdf" else "globe", 16)}</span>'
    meta_html = escape(meta) + (" " + icon("external", 11, 2) if kind == "web" else "")
    tag = found_tag(found) if found else ""
    inner = (f'<div class="ia-src__top">{tile}<div class="ia-src__id"><div class="ia-src__title">{escape(title)}</div>'
             f'<div class="ia-src__meta">{meta_html}</div></div>{tag}</div>'
             f'<p class="ia-src__snip">{escape(snippet)}</p>')
    if url:
        return f'<a class="ia-src" href="{escape(url)}" target="_blank" rel="noopener">{inner}</a>'
    return f'<div class="ia-src">{inner}</div>'


def sources(cards):
    return (f'<div class="ia-sources"><div class="ia-label">Sources · {len(cards)}</div>'
            f'<div class="ia-sources__grid">{"".join(cards)}</div></div>')


def no_sources(text="No sources: answered from general knowledge."):
    return f'<div class="ia-nosrc">{icon("book", 14)}{escape(text)}</div>'


# ---------- Trends ----------
def kpi(label, value, sub="", tone="", ic=None, dot=None, word=False):
    """tone: '' | alert. dot: ok | warn | off (data-source tile)."""
    lab = (icon(ic, 14) if ic else "") + escape(label)
    d = f'<span class="ia-dot ia-dot--{dot}"></span>' if dot else ""
    vcls = "ia-kpi__value" + (" ia-kpi__value--word" if word else "")
    s = f'<div class="ia-kpi__sub">{escape(sub)}</div>' if sub else ""
    return (f'<div class="ia-kpi{" ia-kpi--" + tone if tone else ""}"><div class="ia-kpi__label">{lab}</div>'
            f'<div class="{vcls}">{d}{escape(str(value))}</div>{s}</div>')


def kpi_strip(tiles):
    return f'<div class="ia-kpis">{"".join(tiles)}</div>'


def risk_chip(level):
    level = level.upper()
    return f'<span class="ia-risk ia-risk--{level.lower()}">{level}</span>'


def growth(pct):
    if pct is None:  # no earlier window to compare with
        return '<span class="ia-growth ia-growth--down">n/a</span>'
    pct = round(pct)
    up = pct >= 0
    arrow = icon("arrow_up", 12, 2.4) if up else '<span aria-hidden="true">↓</span>'
    return f'<span class="ia-growth{"" if up else " ia-growth--down"}">{arrow}{"+" if up else "−"}{abs(pct)}%</span>'


def mood(v):
    """v in [-1, 1]; bar grows from the centre line. The signed number is always shown."""
    w = abs(v) * 50
    left = 50 if v >= 0 else 50 - w
    cls = "pos" if v >= 0 else "neg"
    txt = f'{"+" if v > 0 else ("−" if v < 0 else "")}{abs(v):.2f}'
    return (f'<span class="ia-mood"><span class="ia-mood__track"><span class="ia-mood__bar ia-mood__bar--{cls}" '
            f'style="left:{left:.0f}%;width:{w:.0f}%"></span></span><span class="ia-mood__val">{txt}</span></span>')


def trend_table(rows):
    """rows: dicts with trend, category, posts, growth, mood, risk."""
    head = ('<thead><tr><th scope="col" style="width:34%">Trend</th><th scope="col" style="width:15%">Category</th>'
            '<th scope="col" class="ia-num" style="width:9%;text-align:right">Posts</th><th scope="col" style="width:11%">Growth</th>'
            '<th scope="col" style="width:17%">Mood</th><th scope="col" style="width:14%">Risk</th></tr></thead>')
    body = "".join(
        f'<tr><th scope="row"><span class="ia-trend__name">{escape(r["trend"])}</span></th>'
        f'<td><span class="ia-cat">{escape(r["category"])}</span></td><td class="ia-num">{r["posts"]}</td>'
        f'<td>{growth(r["growth"])}</td><td>{mood(r["mood"])}</td><td>{risk_chip(r["risk"])}</td></tr>'
        for r in rows)
    return f'<div class="ia-tablewrap"><table class="ia-table">{head}<tbody>{body}</tbody></table></div>'


# ---------- Notices ----------
_NOTICE_ICON = {"blocked": "shield_x", "masked": "eye_off", "fallback": "handover", "warning": "alert", "info": "info"}


def notice(kind, title, body="", extra=""):
    """kind: blocked | masked | fallback | warning | info. body may hold inline HTML (masks, <b>)."""
    b = f'<div class="ia-notice__body">{body}</div>' if body else ""
    return (f'<div class="ia-notice ia-notice--{kind}" role="{"alert" if kind == "blocked" else "status"}">'
            f'<span class="ia-notice__icon">{icon(_NOTICE_ICON[kind], 16, 2)}</span>'
            f'<div class="ia-notice__main"><div class="ia-notice__title">{escape(title)}</div>{b}{extra}</div></div>')


def handover_notice(reason):
    row = (f'<div class="ia-notice__row">{route_badge("documents", tried=True)}'
           f'<span style="color:#5B6675">{icon("arrow_right", 14)}</span>{route_badge("web")}</div>')
    return notice("fallback", "Your documents didn't answer this, so it was handed over to web search", escape(reason), row)


def mask(text):
    return f'<span class="ia-mask">{escape(text)}</span>'


# ---------- Header + sidebar ----------
def header_bar(pills):
    """pills: list of (state, bold, rest) e.g. ("ok", "3", "documents · 148 chunks")."""
    p = "".join(f'<span class="ia-hpill"><span class="ia-dot ia-dot--{s}"></span><b>{escape(b)}</b> {escape(r)}</span>'
                for s, b, r in pills)
    return (f'<div class="ia-header"><div class="ia-brand"><span class="ia-brand__mark">{icon("shield_check", 20, 2)}</span>'
            f'<div><div class="ia-brand__name">Insurance AI Assistant</div><div class="ia-brand__sub">'
            f'Internal · documents, web search and market trends in one chat</div></div></div>'
            f'<div class="ia-header__status">{p}</div></div>')


def section_title(text, ic):
    return f'<div class="ia-section-title">{icon(ic, 14, 2)}{escape(text)}</div>'


def status_rows(rows):
    """rows: (state, label, value); state ok | warn | off. Value text always states the condition."""
    r = "".join(f'<div class="ia-srow"><span class="ia-dot ia-dot--{s}"></span><span class="ia-srow__label">{escape(l)}</span>'
                f'<span class="ia-srow__value" title="{escape(v)}">{escape(v)}</span></div>' for s, l, v in rows)
    return f'<div class="ia-card">{r}</div>'


def pii_rules(rules):
    """rules: (name, action) with action redact | block | mask."""
    r = "".join(f'<div class="ia-rule"><span class="ia-rule__name">{escape(n)}</span>'
                f'<span class="ia-act ia-act--{escape(a)}">{escape(a.upper())}</span></div>' for n, a in rules)
    return f'<div class="ia-card">{r}</div>'


def people_list(people):
    """people: (name, source doc)."""
    def initials(n):
        return "".join(w[0] for w in n.replace(".", " ").split()[:2]).upper()
    r = "".join(f'<div class="ia-person"><span class="ia-avatar">{initials(n)}</span><span>{escape(n)}</span>'
                f'<span class="ia-person__src">{escape(s)}</span></div>' for n, s in people)
    return f'<div class="ia-card">{r}</div>'


# ---------- Routing diagram ----------
def routing_diagram(question, taken, tried=None, note=""):
    """taken: documents | web | general | trends. tried: a route attempted first (e.g. documents)."""
    arrow = f'<span class="ia-arrow">{icon("arrow_right", 16)}</span>'
    branches = ""
    for key in ("documents", "web", "general", "trends"):
        label, ic = ROUTES[key]
        if key == taken:
            state, tag = "is-taken", "Taken"
        elif key == tried:
            state, tag = "is-tried", "Tried"
        else:
            state, tag = "is-idle", ""
        branches += (f'<div class="ia-branch ia-branch--{key} {state}">{icon(ic, 14, 2)}<span>{label}</span>'
                     f'<span class="ia-branch__tag">{tag}</span></div>')
    html = (f'<div class="ia-flow">'
            f'<div class="ia-node">{icon("message", 15)}<div><div class="ia-node__k">Question</div>'
            f'<div class="ia-node__t" title="{escape(question)}">{escape(question)}</div></div></div>{arrow}'
            f'<div class="ia-node ia-node--router">{icon("route", 15)}<div><div class="ia-node__k">Router</div>'
            f'<div class="ia-node__t">LLM picks one</div></div></div>{arrow}'
            f'<div class="ia-branches">{branches}</div>{arrow}'
            f'<div class="ia-node">{icon("shield_check", 15)}<div><div class="ia-node__k">Output guard</div>'
            f'<div class="ia-node__t">Answer</div></div></div></div>')
    if note:
        html += f'<div class="ia-flow__note">{escape(note)}</div>'
    return html


# ---------- Altair charts (category share pie, compliance-risk donut) ----------
CATEGORY_COLORS = ["#10243A", "#0E7C6B", "#4C7DC4", "#C9A227", "#8D6FB5", "#7FB7A9", "#B9B3A3"]
RISK_DOMAIN = ["HIGH", "MEDIUM", "LOW", "NONE"]
RISK_COLORS = ["#B8461A", "#D98A2B", "#E2C14B", "#2E7D4F"]


def register_altair_theme():
    import altair as alt

    def _theme():
        font = "Segoe UI, -apple-system, Roboto, Arial, sans-serif"
        return {"config": {
            "background": "transparent", "view": {"stroke": None},
            "font": font,
            "legend": {"labelFontSize": 12.5, "labelColor": "#3D4C5C", "titleFontSize": 11, "titleColor": "#5B6675",
                       "symbolType": "square", "symbolSize": 110, "orient": "right"},
            "title": {"fontSize": 13.5, "fontWeight": 600, "color": "#10243A", "anchor": "start"},
            "arc": {"stroke": "#FFFFFF", "strokeWidth": 2},
        }}
    try:  # Altair 5.5+
        alt.theme.register("insurance", enable=True)(_theme)
    except AttributeError:  # older Altair
        alt.themes.register("insurance", _theme)
        alt.themes.enable("insurance")


def category_pie(df):
    """df columns: category, posts."""
    import altair as alt
    return alt.Chart(df, title="Share by category").mark_arc().encode(
        theta=alt.Theta("posts:Q", stack=True),
        color=alt.Color("category:N", scale=alt.Scale(range=CATEGORY_COLORS), title=None,
                        sort=alt.SortField("posts", order="descending")),
        order=alt.Order("posts:Q", sort="descending"),
        tooltip=["category", "posts"]).properties(height=200)


def risk_donut(df):
    """df columns: risk (HIGH/MEDIUM/LOW/NONE), trends."""
    import altair as alt
    return alt.Chart(df, title="Compliance risk").mark_arc(innerRadius=52).encode(
        theta=alt.Theta("trends:Q", stack=True),
        color=alt.Color("risk:N", scale=alt.Scale(domain=RISK_DOMAIN, range=RISK_COLORS), sort=RISK_DOMAIN, title=None),
        order=alt.Order("risk_order:Q"),
        tooltip=["risk", "trends"]).transform_calculate(
        risk_order="indexof(['HIGH','MEDIUM','LOW','NONE'], datum.risk)").properties(height=200)
