"""Orbit Wars game visualizer (Streamlit + Plotly). Pure JSON renderer — no torch/engine needed.

  streamlit run viz.py --server.port 8501 --server.headless true
Reads recordings/*.json (produced by record_game.py). Scrub turns; planets colored by owner with
ship counts, fleets in flight, the sun, and the total-ships score curve.
"""
import streamlit as st
import json, glob, os
import plotly.graph_objects as go

st.set_page_config(page_title="Orbit Wars", layout="wide")
REC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
COLORS = {-1: "#888888", 0: "#3a7bd5", 1: "#d53a3a", 2: "#3ad57b", 3: "#d5a93a"}
BG = "#0e1117"

files = sorted(glob.glob(os.path.join(REC, "*.json")))
if not files:
    st.warning("No recordings in %s — run record_game.py first." % REC); st.stop()

names = [os.path.basename(f) for f in files]
sel = st.sidebar.selectbox("Game", names, index=len(names) - 1)
if st.sidebar.button("🔄 refresh list"):
    st.rerun()
data = json.load(open(os.path.join(REC, sel)))
frames, meta = data["frames"], data["meta"]
specs = meta.get("specs", [meta["A"], meta["B"]])
st.sidebar.markdown("**A (P0):** `%s`" % meta["A"])
st.sidebar.markdown("**B (P1):** `%s`" % meta["B"])
st.sidebar.markdown("**seed:** %s · **steps:** %s" % (meta["seed"], meta["steps"]))
st.sidebar.markdown("**final reward:** %s" % meta["final_reward"])


def score_of(fr, pl):
    s = fr["score"]
    return s.get(str(pl), s.get(pl, 0))


t = st.slider("Turn", 0, len(frames) - 1, 0)
fr = frames[t]
c1, c2 = st.columns([3, 2])

with c1:
    fig = go.Figure()
    fig.add_shape(type="circle", x0=40, y0=40, x1=60, y1=60, fillcolor="#ffcc00",
                  opacity=0.30, line=dict(color="orange"))
    byo = {}
    for pid, owner, x, y, r, ships, prod in fr["planets"]:
        d = byo.setdefault(owner, {"x": [], "y": [], "s": [], "t": [], "h": []})
        d["x"].append(x); d["y"].append(y); d["s"].append(12 + 6 * r); d["t"].append(str(ships))
        d["h"].append("P%d  owner %d  ships %d  prod %d" % (pid, owner, ships, prod))
    for owner, d in sorted(byo.items()):
        fig.add_trace(go.Scatter(x=d["x"], y=d["y"], mode="markers+text",
            marker=dict(size=d["s"], color=COLORS.get(owner, "#888"), line=dict(width=1.2, color="white")),
            text=d["t"], textposition="middle center", textfont=dict(size=9, color="white"),
            hovertext=d["h"], hoverinfo="text", name="planets P%d" % owner))
    fbyo = {}
    for owner, x, y, ships in fr["fleets"]:
        d = fbyo.setdefault(owner, {"x": [], "y": [], "s": [], "h": []})
        d["x"].append(x); d["y"].append(y); d["s"].append(5 + 2.2 * (ships ** 0.33))
        d["h"].append("fleet P%d  %d ships" % (owner, ships))
    for owner, d in sorted(fbyo.items()):
        fig.add_trace(go.Scatter(x=d["x"], y=d["y"], mode="markers",
            marker=dict(size=d["s"], color=COLORS.get(owner, "#888"), symbol="diamond", opacity=0.65,
                        line=dict(width=0.5, color="white")),
            hovertext=d["h"], hoverinfo="text", name="fleets P%d" % owner))
    fig.update_xaxes(range=[0, 100], showgrid=False, zeroline=False, visible=False)
    fig.update_yaxes(range=[0, 100], scaleanchor="x", showgrid=False, zeroline=False, visible=False)
    fig.update_layout(width=680, height=680, title="turn %d" % fr["step"], showlegend=True,
                      plot_bgcolor=BG, paper_bgcolor=BG, font_color="white", margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    players = meta["players"]
    steps = [f["step"] for f in frames]
    sfig = go.Figure()
    for pl in range(players):
        sfig.add_trace(go.Scatter(x=steps, y=[score_of(f, pl) for f in frames], mode="lines",
            name="P%d (%s)" % (pl, specs[pl] if pl < len(specs) else "?"),
            line=dict(color=COLORS.get(pl), width=2)))
    sfig.add_vline(x=fr["step"], line_dash="dash", line_color="white")
    sfig.update_layout(height=300, title="total ships (planets + fleets)", plot_bgcolor=BG,
                       paper_bgcolor=BG, font_color="white", margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(sfig, use_container_width=True)
    cur = {pl: score_of(fr, pl) for pl in range(players)}
    cols = st.columns(players)
    for pl in range(players):
        cols[pl].metric("P%d ships" % pl, cur[pl])
    npl = {pl: sum(1 for p in fr["planets"] if p[1] == pl) for pl in range(players)}
    st.write("planets: " + "  ".join("P%d=%d" % (pl, npl[pl]) for pl in range(players)) +
             "   neutral=%d" % sum(1 for p in fr["planets"] if p[1] == -1))
