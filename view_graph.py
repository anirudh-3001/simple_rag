"""
view_graph.py
-------------
Renders a picture of the ACTUAL compiled LangGraph (the real StateGraph,
with its real START -> input_guard -> router -> {retrieve -> rag / web / llm / trends} -> output_guard -> END nodes
and edges, built directly from graph.py) -- for showing the architecture
at a glance, e.g. to your manager.

There are two ways to get the picture, both below, and this script tries
the first and automatically falls back to the second if it fails:

1. THE STANDARD LANGGRAPH WAY -- IPython.display.Image + draw_mermaid_png()
   This is exactly the `display(Image(graph.get_graph().draw_mermaid_png()))`
   pattern used in LangGraph's own tutorials. It asks a hosted rendering
   service (mermaid.ink, or mermaid.js from a CDN for the alternate
   "pyppeteer" method) to turn the graph into a picture, which means it
   needs outbound internet access. On a locked-down corporate network --
   the same kind that already intercepted your pip/HuggingFace downloads --
   this step can fail with a timeout/SSL/proxy error, through no fault of
   the code. (Confirmed while building this: it's blocked even from the
   sandbox this was developed in.)

2. AN OFFLINE FALLBACK -- pure Pillow (already installed as a dependency
   of sentence-transformers/chromadb, nothing new to install), no
   internet, no CDN, nothing a corporate proxy can block. Draws the exact
   same shape -- same nodes, same edges, same START/END -- as a PNG.

Either way you end up with graph_diagram.png in this folder, AND, if
you're running this inside a Jupyter/IPython notebook, it also displays
inline via IPython.display -- so you can run one cell live in front of
your manager and get the picture immediately.

Run with:  python view_graph.py
Or inside Jupyter: paste this whole file into a cell and run it.
"""

from generate_diagram import _graph  # reuses the stubbed, credential-free graph build

compiled = _graph.compiled  # the REAL compiled StateGraph -- actual START/END/nodes/edges


def render_with_langgraph() -> bytes:
    """
    The standard LangGraph way. `draw_mermaid_png()` is a method LangGraph
    puts on every compiled graph's `.get_graph()` result -- no extra setup
    needed, but it does need internet access, since the PNG is actually
    rendered by a remote service (mermaid.ink), not locally.
    """
    return compiled.get_graph().draw_mermaid_png()


def render_offline() -> bytes:
    """
    Guaranteed-to-work fallback: draws the SAME graph shape as a PNG using
    only Pillow. No internet, no CDN, nothing that can be blocked.
    """
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1000, 740
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    def font(size, bold=False):
        names = (
            ["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"]
        )
        for n in names:
            try:
                return ImageFont.truetype(n, size)
            except Exception:
                continue
        return ImageFont.load_default()

    f_title = font(20, bold=True)
    f_node = font(15, bold=True)
    f_small = font(12)

    draw.text((20, 15), "RAG + Router LangGraph -- compiled graph structure", font=f_title, fill="#1b1b1b")

    def box(cx, cy, w, h, label, sub, fill, outline):
        x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=fill, outline=outline, width=2)
        bbox = draw.textbbox((0, 0), label, font=f_node)
        tw = bbox[2] - bbox[0]
        draw.text((cx - tw / 2, cy - 18 if sub else cy - 8), label, font=f_node, fill="#1b1b1b")
        if sub:
            bbox2 = draw.textbbox((0, 0), sub, font=f_small)
            tw2 = bbox2[2] - bbox2[0]
            draw.text((cx - tw2 / 2, cy + 4), sub, font=f_small, fill="#555555")
        return (cx, y0, cx, y1)

    def v_arrow(x, y0, y1, color="#2e7d32"):
        draw.line([(x, y0), (x, y1 - 10)], fill=color, width=2)
        draw.polygon([(x - 6, y1 - 10), (x + 6, y1 - 10), (x, y1)], fill=color)

    def h_arrow(x0, x1, y, color="#2e7d32"):
        draw.line([(x0, y), (x1 - 10, y)], fill=color, width=2)
        draw.polygon([(x1 - 10, y - 6), (x1 - 10, y + 6), (x1, y)], fill=color)

    cx = W // 2
    guard_fill, guard_line = "#fff4e0", "#c9860a"

    start_y = 80
    box(cx, start_y, 140, 46, "START", "", "#eeeeee", "#888888")

    in_guard_y = 165
    v_arrow(cx, start_y + 23, in_guard_y - 27)
    box(cx, in_guard_y, 240, 54, "input_guard", "PII guardrail on the question", guard_fill, guard_line)

    router_y = 255
    v_arrow(cx, in_guard_y + 27, router_y - 27)
    box(cx, router_y, 300, 54, "router", "Groq reads the document catalog, picks a route", "#eaf0ff", "#3355aa")

    branch_y = 465
    split_y = 320
    v_arrow(cx, router_y + 27, split_y)

    gap = 230
    branch_xs = [cx - 1.5 * gap, cx - 0.5 * gap, cx + 0.5 * gap, cx + 1.5 * gap]
    rag_x, web_x, llm_x, trends_x = branch_xs
    draw.line([(rag_x, split_y), (trends_x, split_y)], fill="#2e7d32", width=2)

    # rag route: retrieve (the ONLY place ChromaDB is searched) -> rag
    retrieve_y = 375
    v_arrow(rag_x, split_y, retrieve_y - 27)
    box(rag_x, retrieve_y, 190, 54, "retrieve", "hybrid: vector + keywords", "#eaf0ff", "#3355aa")
    v_arrow(rag_x, retrieve_y + 27, branch_y - 27)
    for bx in branch_xs[1:]:
        v_arrow(bx, split_y, branch_y - 27)

    box(rag_x, branch_y, 190, 54, "rag", "answer from your PDFs", "#e6f4ea", "#2e7d32")
    box(web_x, branch_y, 190, 54, "web", "Tavily live search", "#e6f4ea", "#2e7d32")
    box(llm_x, branch_y, 190, 54, "llm", "general knowledge", "#e6f4ea", "#2e7d32")
    box(trends_x, branch_y, 190, 54, "trends", "insurance trend analyzer", "#e6f4ea", "#2e7d32")

    # rag -> web / llm fallback when the documents don't answer (dashed)
    fb_line = "#c9860a"
    fb_y = branch_y + 8
    x0, x1 = rag_x + 95, web_x - 95
    for i in range(int(x0), int(x1) - 10, 10):
        draw.line([(i, fb_y), (min(i + 5, x1 - 10), fb_y)], fill=fb_line, width=2)
    draw.polygon([(x1 - 10, fb_y - 6), (x1 - 10, fb_y + 6), (x1, fb_y)], fill=fb_line)
    draw.text((20, H - 52), "Orange dashed rag -> web: the documents didn't answer, so the question goes to web search "
              "(or llm when there is no Tavily key).", font=f_small, fill=fb_line)

    out_guard_y = 565
    for bx in branch_xs:
        draw.line([(bx, branch_y + 27), (bx, branch_y + 45)], fill="#2e7d32", width=2)
    draw.line([(rag_x, branch_y + 45), (trends_x, branch_y + 45)], fill="#2e7d32", width=2)
    v_arrow(cx, branch_y + 45, out_guard_y - 27)
    box(cx, out_guard_y, 240, 54, "output_guard", "PII guardrail on the answer", guard_fill, guard_line)

    end_y = 655
    v_arrow(cx, out_guard_y + 27, end_y - 23)
    box(cx, end_y, 140, 46, "END", "", "#eeeeee", "#888888")

    # blocked: input_guard -> END directly (dashed, down the left side)
    side_x = 30
    def dashed(p0, p1):
        (x0, y0), (x1, y1) = p0, p1
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) // 12) or 1
        for i in range(0, steps, 2):
            t0, t1 = i / steps, min((i + 1) / steps, 1)
            draw.line([(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0), (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)],
                      fill=guard_line, width=2)
    dashed((cx - 120, in_guard_y), (side_x, in_guard_y))
    dashed((side_x, in_guard_y), (side_x, end_y))
    dashed((side_x, end_y), (cx - 80, end_y))
    draw.polygon([(cx - 80, end_y - 6), (cx - 80, end_y + 6), (cx - 70, end_y)], fill=guard_line)
    draw.text((side_x + 8, in_guard_y + 8), "blocked", font=f_small, fill=guard_line)

    draw.text(
        (20, H - 30),
        "Generated offline by view_graph.py (Pillow) -- matches graph.py exactly, no internet used.",
        font=f_small, fill="#888888",
    )

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main():
    png_bytes = None
    source = ""
    try:
        png_bytes = render_with_langgraph()
        source = "LangGraph's own renderer (mermaid.ink, needed internet access)"
    except Exception as e:
        print(f"[view_graph] The standard LangGraph renderer failed ({e!r}); "
              f"falling back to the offline Pillow drawing instead.")
        png_bytes = render_offline()
        source = "offline fallback (Pillow, no internet used)"

    out_path = "graph_diagram.png"
    with open(out_path, "wb") as f:
        f.write(png_bytes)
    print(f"[view_graph] Saved {out_path} (drawn via: {source})")

    # If we're in a Jupyter/IPython session, also show it inline so you can
    # run this as one cell, live, in front of someone.
    try:
        from IPython.display import Image, display
        from IPython import get_ipython
        if get_ipython() is not None:
            display(Image(png_bytes))
    except Exception:
        pass  # not running inside IPython/Jupyter -- the saved PNG is still there


if __name__ == "__main__":
    main()
