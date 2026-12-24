"""Reusable minimalist UI components for the Vision3D Streamlit application."""

from __future__ import annotations

import html
from typing import Any, Mapping, Optional, Sequence

import streamlit as st

from app.theme import ThemePalette, get_theme


def active_palette() -> ThemePalette:
    return get_theme(st.session_state.get("theme", "dark"))


def logo_svg(accent_color: str) -> str:
    """Clean geometric wireframe 3D cube mark."""
    return (
        f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<path d="M12 2.5L20.5 7.25V16.75L12 21.5L3.5 16.75V7.25L12 2.5Z" '
        f'stroke="{accent_color}" stroke-width="1.75" stroke-linejoin="round"/>'
        f'<path d="M12 21.5V12M12 12L20.5 7.25M12 12L3.5 7.25" '
        f'stroke="{accent_color}" stroke-width="1.5" stroke-linejoin="round"/>'
        f'</svg>'
    )


def render_section_heading(title: str, description: str = "", anchor_id: str = "") -> None:
    anchor_html = f'<div id="{html.escape(anchor_id)}"></div>' if anchor_id else ""
    desc_html = f'<p class="v3d-section-desc">{html.escape(description)}</p>' if description else ""
    st.markdown(
        f"{anchor_html}"
        f'<div class="v3d-section-head">'
        f'<h2 class="v3d-section-title">{html.escape(title)}</h2>'
        f"{desc_html}</div>",
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, sub: Optional[str] = None) -> None:
    sub_html = f'<div class="v3d-kpi-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="v3d-kpi">'
        f'<div class="v3d-kpi-label">{html.escape(label)}</div>'
        f'<div class="v3d-kpi-value">{html.escape(value)}</div>'
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


def render_notice(text_html: str, warning: bool = False) -> None:
    cls = "v3d-notice v3d-notice-warn" if warning else "v3d-notice"
    st.markdown(f'<div class="{cls}">{text_html}</div>', unsafe_allow_html=True)


def render_tag(text: str, variant: str = "default") -> str:
    cls = {
        "accent": "v3d-tag v3d-tag-accent",
        "ok": "v3d-tag v3d-tag-ok",
        "warn": "v3d-tag v3d-tag-warn",
    }.get(variant, "v3d-tag")
    return f'<span class="{cls}">{html.escape(text)}</span>'


def render_file_meta(name: str, dimensions: str, size_str: str, extra: str = "") -> None:
    extra_html = f"<span>Encoding: <b>{html.escape(extra)}</b></span>" if extra else ""
    st.markdown(
        f'<div class="v3d-meta-bar">'
        f'<span>File: <b>{html.escape(name)}</b></span>'
        f'<span>Size: <b>{html.escape(dimensions)}</b></span>'
        f'<span>Disk: <b>{html.escape(size_str)}</b></span>'
        f"{extra_html}</div>",
        unsafe_allow_html=True,
    )


def render_table(rows: Sequence[Mapping[str, Any]], max_rows: int = 200) -> None:
    """Render a clean theme-aware HTML table without importing pyarrow."""
    if not rows:
        st.info("No rows to display.")
        return

    columns = list(rows[0].keys())
    shown = rows[:max_rows]
    header_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in columns)
    body_parts = []
    for row in shown:
        tds = "".join(
            f"<td>{html.escape('—' if row.get(col) is None else str(row.get(col)))}</td>"
            for col in columns
        )
        body_parts.append(f"<tr>{tds}</tr>")

    st.markdown(
        f'<div class="v3d-table-wrap"><table class="v3d-table">'
        f"<thead><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(body_parts)}</tbody></table></div>",
        unsafe_allow_html=True,
    )
    if len(rows) > max_rows:
        st.caption(f"Showing first {max_rows} of {len(rows)} rows.")
