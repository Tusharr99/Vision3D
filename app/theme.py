"""Refined dark and light theme tokens and CSS for the Vision3D web application."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ThemePalette:
    name: str
    bg: str
    surface: str
    surface_alt: str
    border: str
    border_strong: str
    text: str
    muted_text: str
    accent: str
    accent_hover: str
    accent_soft: str
    success: str
    warning: str
    danger: str
    plotly_template: str
    grid: str
    scene_bg: str


THEMES: Dict[str, ThemePalette] = {
    "dark": ThemePalette(
        name="dark",
        bg="#0B0F14",
        surface="#111722",
        surface_alt="#171F2C",
        border="#232E3F",
        border_strong="#334155",
        text="#F1F5F9",
        muted_text="#94A3B8",
        accent="#0EA5E9",
        accent_hover="#38BDF8",
        accent_soft="rgba(14, 165, 233, 0.12)",
        success="#10B981",
        warning="#F59E0B",
        danger="#EF4444",
        plotly_template="plotly_dark",
        grid="rgba(148,163,184,0.12)",
        scene_bg="#0E141E",
    ),
    "light": ThemePalette(
        name="light",
        bg="#F8FAFC",
        surface="#FFFFFF",
        surface_alt="#F1F5F9",
        border="#E2E8F0",
        border_strong="#CBD5E1",
        text="#0F172A",
        muted_text="#475569",
        accent="#0EA5E9",
        accent_hover="#0284C7",
        accent_soft="rgba(14, 165, 233, 0.09)",
        success="#059669",
        warning="#D97706",
        danger="#DC2626",
        plotly_template="plotly_white",
        grid="rgba(15,23,42,0.08)",
        scene_bg="#F1F5F9",
    ),
}


def get_theme(theme_name: str) -> ThemePalette:
    return THEMES.get(str(theme_name).lower(), THEMES["dark"])


def build_css(p: ThemePalette) -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {{
    --v3d-bg: {p.bg};
    --v3d-surface: {p.surface};
    --v3d-surface-alt: {p.surface_alt};
    --v3d-border: {p.border};
    --v3d-border-strong: {p.border_strong};
    --v3d-text: {p.text};
    --v3d-muted: {p.muted_text};
    --v3d-accent: {p.accent};
    --v3d-accent-hover: {p.accent_hover};
    --v3d-accent-soft: {p.accent_soft};
}}

html, body, .stApp {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background-color: {p.bg};
    color: {p.text};
}}

code, pre, .v3d-mono {{
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}}

/* Hide Streamlit default header chrome & keep centered max-width container */
header[data-testid="stHeader"] {{
    background: transparent;
    height: 0.5rem;
}}
#MainMenu, footer {{
    visibility: hidden;
}}

.block-container {{
    max-width: 1200px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}}

/* Typography */
h1, h2, h3, h4, h5, h6, p, label, span, li {{
    color: {p.text};
}}
a {{
    color: {p.accent};
    text-decoration: none;
}}
a:hover {{
    color: {p.accent_hover};
}}

/* Compact top bar */
.v3d-brand {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.25rem 0;
}}
.v3d-logo-box {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background-color: {p.accent_soft};
    border: 1px solid {p.accent};
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.v3d-brand-title {{
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {p.text};
    line-height: 1.15;
    margin: 0;
}}
.v3d-brand-sub {{
    font-size: 0.80rem;
    color: {p.muted_text};
    margin: 0.08rem 0 0 0;
    line-height: 1.25;
}}
.v3d-nav-links {{
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 1.1rem;
    height: 38px;
    font-size: 0.86rem;
    font-weight: 500;
}}
.v3d-nav-links a {{
    color: {p.muted_text};
    padding: 0.25rem 0.1rem;
    transition: color 0.15s ease;
}}
.v3d-nav-links a:hover {{
    color: {p.text};
}}
.v3d-divider {{
    height: 1px;
    background-color: {p.border};
    margin: 0.85rem 0 1.35rem 0;
    border: none;
}}

/* Section headings */
.v3d-section-head {{
    margin: 0.4rem 0 0.9rem 0;
}}
.v3d-section-title {{
    font-size: 1.08rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: {p.text};
    margin: 0;
}}
.v3d-section-desc {{
    font-size: 0.85rem;
    color: {p.muted_text};
    margin: 0.2rem 0 0 0;
}}

/* Panel cards */
.v3d-panel {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.8rem;
}}
.v3d-panel-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.25rem;
}}
.v3d-panel-title {{
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {p.text};
}}
.v3d-panel-desc {{
    font-size: 0.82rem;
    color: {p.muted_text};
    margin: 0 0 0.55rem 0;
}}

/* Tags / badges */
.v3d-tag {{
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid {p.border_strong};
    color: {p.muted_text};
    background-color: {p.surface_alt};
}}
.v3d-tag-accent {{
    border-color: {p.accent};
    color: {p.accent};
    background-color: {p.accent_soft};
}}
.v3d-tag-ok {{
    border-color: {p.success};
    color: {p.success};
    background-color: rgba(16, 185, 129, 0.10);
}}
.v3d-tag-warn {{
    border-color: {p.warning};
    color: {p.warning};
    background-color: rgba(245, 158, 11, 0.10);
}}

/* Custom styling for native Streamlit drag-and-drop file uploader */
[data-testid="stFileUploader"] {{
    background: transparent;
}}
[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {{
    background-color: {p.surface_alt};
    border: 1.5px dashed {p.border_strong};
    border-radius: 10px;
    padding: 1.35rem 1.1rem;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}}
[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: {p.accent};
    background-color: {p.accent_soft};
}}
[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button {{
    background-color: {p.surface};
    color: {p.text};
    border: 1px solid {p.border_strong};
    border-radius: 7px;
    font-size: 0.82rem;
    font-weight: 500;
    padding: 0.35rem 0.85rem;
}}
[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:hover {{
    border-color: {p.accent};
    color: {p.accent};
}}
[data-testid="stFileUploader"] small {{
    color: {p.muted_text} !important;
    font-size: 0.76rem;
}}

/* File metadata row */
.v3d-meta-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1rem;
    align-items: center;
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 0.45rem 0.75rem;
    margin: 0.45rem 0 0.55rem 0;
    font-size: 0.78rem;
    color: {p.muted_text};
}}
.v3d-meta-bar b {{
    color: {p.text};
    font-weight: 500;
}}

/* Primary & secondary buttons */
button[kind="primary"] {{
    background-color: {p.accent} !important;
    border: 1px solid {p.accent} !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.90rem !important;
    padding: 0.52rem 1.35rem !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}}
button[kind="primary"] * {{
    color: #FFFFFF !important;
}}
button[kind="primary"]:hover:not(:disabled) {{
    background-color: {p.accent_hover} !important;
    border-color: {p.accent_hover} !important;
}}
button[kind="primary"]:disabled {{
    opacity: 0.45 !important;
    cursor: not-allowed !important;
}}
button[kind="secondary"], [data-testid="stDownloadButton"] button {{
    background-color: {p.surface} !important;
    color: {p.text} !important;
    border: 1px solid {p.border_strong} !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
}}
button[kind="secondary"]:hover, [data-testid="stDownloadButton"] button:hover {{
    border-color: {p.accent} !important;
    color: {p.accent} !important;
}}

/* Metric cards */
.v3d-kpi {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 10px;
    padding: 0.82rem 1rem;
    margin-bottom: 0.65rem;
}}
.v3d-kpi-label {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {p.muted_text};
    margin-bottom: 0.25rem;
}}
.v3d-kpi-value {{
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {p.text};
    line-height: 1.2;
}}
.v3d-kpi-sub {{
    font-size: 0.76rem;
    color: {p.muted_text};
    margin-top: 0.2rem;
}}

/* Callouts / notices */
.v3d-notice {{
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-left: 3px solid {p.accent};
    border-radius: 8px;
    padding: 0.68rem 0.95rem;
    font-size: 0.83rem;
    color: {p.muted_text};
    margin: 0.55rem 0 0.85rem 0;
    line-height: 1.45;
}}
.v3d-notice b {{
    color: {p.text};
}}
.v3d-notice-warn {{
    border-left-color: {p.warning};
}}

/* Expander styling */
div[data-testid="stExpander"] {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 10px;
}}

/* Theme-aware HTML tables (zero pyarrow) */
.v3d-table-wrap {{
    overflow-x: auto;
    max-height: 360px;
    border: 1px solid {p.border};
    border-radius: 10px;
    background-color: {p.surface};
    margin: 0.4rem 0 0.85rem 0;
}}
.v3d-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.83rem;
    color: {p.text};
}}
.v3d-table thead th {{
    position: sticky;
    top: 0;
    background-color: {p.surface_alt};
    color: {p.muted_text};
    font-weight: 600;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    text-align: left;
    padding: 0.6rem 0.8rem;
    border-bottom: 1px solid {p.border};
    white-space: nowrap;
}}
.v3d-table tbody td {{
    padding: 0.52rem 0.8rem;
    border-bottom: 1px solid {p.border};
    color: {p.text};
    white-space: nowrap;
}}
.v3d-table tbody tr:last-child td {{
    border-bottom: none;
}}
.v3d-table tbody tr:hover {{
    background-color: {p.surface_alt};
}}

/* About & Capabilities grid */
.v3d-cap-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.65rem;
    margin: 0.75rem 0 0.9rem 0;
}}
.v3d-cap-item {{
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 0.62rem 0.85rem;
    font-size: 0.83rem;
    color: {p.text};
    font-weight: 500;
}}
.v3d-tech-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.5rem;
}}
.v3d-tech-chip {{
    padding: 0.22rem 0.65rem;
    border-radius: 6px;
    border: 1px solid {p.border};
    background-color: {p.surface_alt};
    font-size: 0.77rem;
    font-weight: 500;
    color: {p.muted_text};
}}

/* Numbered How to Use steps */
.v3d-steps-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.75rem;
    margin: 0.6rem 0 0.8rem 0;
}}
.v3d-step-card {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 10px;
    padding: 0.95rem 1rem;
}}
.v3d-step-num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 6px;
    background-color: {p.accent_soft};
    border: 1px solid {p.accent};
    color: {p.accent};
    font-size: 0.76rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}}
.v3d-step-title {{
    font-size: 0.88rem;
    font-weight: 600;
    color: {p.text};
    margin: 0 0 0.3rem 0;
}}
.v3d-step-body {{
    font-size: 0.79rem;
    color: {p.muted_text};
    line-height: 1.48;
    margin: 0;
}}

/* Radio theme switcher compact polish */
div[data-testid="stRadio"] > div {{
    gap: 0.35rem;
}}
div[data-testid="stRadio"] label {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 7px;
    padding: 0.22rem 0.62rem;
    font-size: 0.78rem;
}}

/* Footer */
.v3d-footer {{
    border-top: 1px solid {p.border};
    margin-top: 2rem;
    padding-top: 0.9rem;
    font-size: 0.78rem;
    color: {p.muted_text};
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}}

/* Responsive adjustments */
@media (max-width: 768px) {{
    .block-container {{
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }}
    .v3d-nav-links {{
        justify-content: flex-start;
        height: auto;
        margin-top: 0.4rem;
    }}
}}
</style>
"""
