"""Shared presentation components for the DMease workbench."""

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parents[2] / "ui"
SYMBOL = """<svg viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg">
<path d="M22 5Q8 18 22 30Q36 18 22 5" fill="#e8ba76"/>
<path d="M3 14Q18 16 20 32Q4 31 3 14M41 14Q26 16 24 32Q40 31 41 14" fill="currentColor"/>
<path d="M4 30Q22 43 40 30" stroke="currentColor" stroke-width="3" stroke-linecap="round"/></svg>"""
ICONS = {
    "home": "M3 10L12 3L21 10V21H15V14H9V21H3Z",
    "analysis": "M4 4H20V20H4ZM7 12H10L12 8L14 16L16 12H18",
    "records": "M4 4H9L11 7H21V20H3V4ZM7 12H16M7 16H13",
    "graph": "M10 7L5 16M14 7L19 16M8 19H16M12 2a3 3 0 1 0 .01 0M5 16a3 3 0 1 0 .01 0M19 16a3 3 0 1 0 .01 0",
    "research": "M8 3H16M10 3V10L4 20Q3 21 6 21H18Q21 21 20 20L14 10V3M8 14H16",
    "settings": "M4 6H8M12 6H20M4 12H14M18 12H20M4 18H6M10 18H20M10 4a2 2 0 1 0 .01 0M16 10a2 2 0 1 0 .01 0M8 16a2 2 0 1 0 .01 0",
    "leaf": "M3 21L15 9M6 18C-1 3 15 7 21 3C20 10 21 23 6 18Z",
    "user": "M12 3a4 4 0 1 0 .01 0M4 21V19C4 12 20 12 20 19V21Z",
    "file": "M5 3H15L20 8V21H5ZM14 3V9H20M9 13H16M9 17H14",
}


def icon(name):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><path d="{ICONS[name]}"/></svg>')


def picture(svg, alt=""):
    data = b64encode(svg.encode()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/svg+xml;base64,{data}">'


def svg_url(svg):
    return "url(data:image/svg+xml;base64," + b64encode(svg.encode()).decode() + ")"


@lru_cache(maxsize=1)
def theme():
    css = (ASSETS / "workbench.css").read_text(encoding="utf-8")
    art = (ASSETS / "valley.svg").read_text(encoding="utf-8")
    css = css.replace("var(--landscape)", svg_url(art))
    for position, name in enumerate(("home", "analysis", "records", "graph", "research", "settings"), 1):
        css += f'[data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type({position})::before{{mask-image:{svg_url(icon(name))}}}'
    return f"<style>{css}</style>"


def brand(color="#137064"):
    return f"""<div class="brand">{picture(SYMBOL.replace('currentColor', color))}<strong>DMease</strong></div>"""


def login_panel():
    st.html(f"""<div class="login-art">{brand()}
    <h1>中医糖尿病智能辅助诊疗系统</h1>
    <div class="login-line">症状辨识　 /　 证候分析　 /　 中药检索</div></div>""")


def sidebar(owner):
    st.html(f"""<div class="identity">{brand("#92dbc1")}<div>中医糖尿病智能辅助诊疗系统</div></div>
    <div class="profile">{picture(icon('user').replace('currentColor', '#9adfc5'))}<span>{escape(owner)}</span></div>""")


def overview(saved, summary):
    items = [("records", "已保存分析", saved), ("analysis", "标准症状", summary["symptoms"]),
             ("graph", "证候类型", summary["syndromes"]), ("leaf", "中药实体", summary["herbs"])]
    colors = {"records": "#167b6e", "analysis": "#39728e", "graph": "#996523", "leaf": "#588452"}
    tiles = "".join(f'<div><span>{picture(icon(key).replace("currentColor", colors[key]))}</span><section>{label}<strong>{value}</strong></section></div>'
                    for key, label, value in items)
    st.html(f'<div class="overview">{tiles}</div>')


def empty_history():
    st.html(f'<div class="empty"> {picture(icon("file").replace("currentColor", "#75a69d"))}<div><b>尚无分析记录</b>'
            '<br>在“约束与保存”中保存结果后，这里会显示最近 5 条记录。</div></div>')


def workflow(steps):
    labels = "".join(f'<div><span>{n:02}</span>{escape(label.split(" ", 1)[-1])}</div>'
                     for n, label in enumerate(steps, 1))
    st.html(f'<div class="flow">{labels}</div>')


def knowledge_map(name, symptoms, herbs):
    """Draw each distinct symptom and herb on its own row, including shared-symptom counts."""
    height = max(3, len(symptoms), len(herbs)) * 62 + 64
    center = height / 2 + 14
    nodes, links = [], []

    def box(x, y, text, bg, fg):
        safe = escape(text)
        size = min(17, 160 / max(len(text), 1))
        nodes.append(f'<rect x="{x-98}" y="{y-22}" width="196" height="44" rx="12" fill="{bg}"/>'
                     f'<text x="{x}" y="{y+6}" fill="{fg}" font-size="{size}">{safe}</text>')

    for x, label in [(130, "关联症状"), (440, "所选证候"), (750, "共享症状的中药")]:
        nodes.append(f'<text x="{x}" y="30" font-size="15" fill="#516b68">{label}</text>')
    box(440, center, name, "#0c6863", "#ffffff")
    for side, values in enumerate((list(symptoms), [h["herb"]["name"] for h in herbs])):
        for index, label in enumerate(values):
            y = center + (index - (len(values) - 1) / 2) * 62
            if side:
                box(750, y, label, "#fcf0d9", "#805119")
                path = f"M538 {center} C594 {center} 585 {y} 645 {y}"
                nodes.append(f'<text x="620" y="{y-10}" font-size="12" fill="#936228">{herbs[index]["weight"]} 项</text>')
            else:
                box(130, y, label, "#def3ee", "#145f5a")
                path = f"M228 {y} C281 {y} 287 {center} 336 {center}"
            links.append(f'<path d="{path}" fill="none" stroke="#75a8a0" stroke-width="2" marker-end="url(#tip)"/>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {height}" text-anchor="middle"
        role="img" aria-label="{escape(name)}的关联症状与药材">
        <defs><marker id="tip" refX="5" refY="4" markerWidth="8" markerHeight="8" orient="auto">
        <path d="M0 0L6 4L0 8Z" fill="#75a8a0"/></marker></defs>
        {''.join(links)}{''.join(nodes)}</svg>"""
    st.html(f'<div class="relation-map">{picture(svg, name + "的关联症状与药材")}</div>')
    st.caption("连线旁的数字表示共享症状数。图中关联仅供核对，不能据此判定疗效。")
