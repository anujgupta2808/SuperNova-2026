import html
import json
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from rag import (
    NOT_FOUND_MESSAGE,
    answer_question,
    build_faiss_index,
    chunk_pages,
    create_gemini_client,
    extract_pages_from_pdf,
    generate_embeddings,
    get_config,
    get_pdf_hash,
    load_vector_store,
    save_vector_store,
)

APP_DIR = Path(__file__).parent
VECTOR_STORE_DIR = APP_DIR / "vector_store"
SAMPLE_PDF_PATH = APP_DIR / "data" / "sample.pdf"

SUGGESTED_QUESTIONS = [
    "Summarize the main purpose and scope of this document.",
    "What are the key topics or sections covered?",
    "List the most important rules, metrics, or takeaways.",
]

st.set_page_config(
    page_title="PDF Intelligence AI",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_theme_tokens(theme_mode: str) -> Dict[str, str]:
    """Return cohesive, equally crafted color palettes for Dark and Light modes."""
    if theme_mode == "light":
        return {
            "bg_canvas": "#F7F6F2",
            "bg_radial_1": "rgba(79, 70, 229, 0.14)",
            "bg_radial_2": "rgba(13, 148, 136, 0.10)",
            "bg_sidebar": "#E9EEF6",
            "bg_sidebar_end": "#F1F4F9",
            "bg_surface": "#FFFFFF",
            "bg_elevated": "#FAFBFD",
            "bg_hero": "linear-gradient(115deg, #FFFFFF 0%, #F2F0FF 58%, #ECF8F5 100%)",
            "bg_card_alpha": "rgba(255, 255, 255, 0.98)",
            "bg_user_msg": "linear-gradient(135deg, #F1F0FF 0%, #E8E9FF 100%)",
            "bg_ai_msg": "#FFFFFF",
            "bg_input": "#FFFFFF",
            "bg_excerpt": "#F7F9FC",
            "bg_chip": "#F2F3F8",
            "bg_btn": "#FFFFFF",
            "bg_btn_hover": "#EEEDFF",
            "bg_uploader_btn": "#F0EFFF",
            "border_subtle": "#DFE4EC",
            "border_user_msg": "#D8D8F5",
            "border_ai_msg": "#E0E5EB",
            "border_accent": "#BFC6EF",
            "text_primary": "#17243B",
            "text_secondary": "#56657A",
            "text_excerpt": "#26364D",
            "accent_indigo": "#4F46E5",
            "accent_indigo_soft": "#4338CA",
            "accent_teal": "#0F766E",
            "accent_amber": "#D97706",
            "pill_ground_bg": "#E8F5F2",
            "pill_ground_border": "#BBDDD5",
            "pill_ground_text": "#0F766E",
            "pill_cite_bg": "#FFF6E5",
            "pill_cite_border": "#F0D59C",
            "pill_cite_text": "#92400E",
            "pill_guard_bg": "#F0F3F7",
            "pill_guard_border": "#D9E0E8",
            "pill_guard_text": "#334155",
            "shadow_card": "0 16px 40px rgba(31, 48, 79, 0.105)",
            "shadow_msg": "0 6px 18px rgba(31, 48, 79, 0.065)",
            "scroll_track": "#ECEEF2",
            "scroll_thumb": "#C8D0DD",
            "scroll_thumb_hover": "#AAB6C8",
            "telemetry_bg": "linear-gradient(110deg, #F0FAF8 0%, #F2F3FF 100%)",
            "telemetry_badge_bg": "#E2F4EF",
            "telemetry_badge_text": "#0F766E",
            "ra_bg": "#FBFCFE",
            "ra_bar_bg": "#F1F3F9",
            "ra_border": "#DCE2ED",
            "ra_text": "#26364D",
            "ra_muted": "#64748B",
            "ra_line_active": "#EEF1FF",
            "ra_line_border": "#4F46E5",
            "ra_word_active_bg": "#4F46E5",
            "ra_word_active_text": "#FFFFFF",
            "ra_word_spoken": "#0F766E",
        }
    return {
        "bg_canvas": "#0B101B",
        "bg_radial_1": "rgba(99, 102, 241, 0.17)",
        "bg_radial_2": "rgba(45, 212, 191, 0.09)",
        "bg_sidebar": "#0E1525",
        "bg_sidebar_end": "#0B101B",
        "bg_surface": "#111827",
        "bg_elevated": "#172033",
        "bg_hero": "linear-gradient(135deg, rgba(23, 32, 51, 0.94) 0%, rgba(17, 24, 39, 0.96) 100%)",
        "bg_card_alpha": "rgba(17, 24, 39, 0.90)",
        "bg_user_msg": "linear-gradient(135deg, rgba(30, 41, 69, 0.95) 0%, rgba(23, 32, 51, 0.95) 100%)",
        "bg_ai_msg": "rgba(17, 24, 39, 0.92)",
        "bg_input": "#131B2E",
        "bg_excerpt": "rgba(11, 16, 27, 0.80)",
        "bg_chip": "rgba(15, 23, 42, 0.78)",
        "bg_btn": "rgba(23, 32, 51, 0.90)",
        "bg_btn_hover": "rgba(99, 102, 241, 0.20)",
        "bg_uploader_btn": "rgba(99, 102, 241, 0.18)",
        "border_subtle": "rgba(148, 163, 184, 0.16)",
        "border_user_msg": "rgba(129, 140, 248, 0.28)",
        "border_ai_msg": "rgba(148, 163, 184, 0.16)",
        "border_accent": "rgba(99, 102, 241, 0.44)",
        "text_primary": "#E6EDF7",
        "text_secondary": "#94A3B8",
        "text_excerpt": "#CBD5E1",
        "accent_indigo": "#6366F1",
        "accent_indigo_soft": "#818CF8",
        "accent_teal": "#2DD4BF",
        "accent_amber": "#FBBF24",
        "pill_ground_bg": "rgba(45, 212, 191, 0.11)",
        "pill_ground_border": "rgba(45, 212, 191, 0.32)",
        "pill_ground_text": "#99F6E4",
        "pill_cite_bg": "rgba(245, 158, 11, 0.13)",
        "pill_cite_border": "rgba(251, 191, 36, 0.36)",
        "pill_cite_text": "#FCD34D",
        "pill_guard_bg": "rgba(148, 163, 184, 0.12)",
        "pill_guard_border": "rgba(148, 163, 184, 0.28)",
        "pill_guard_text": "#CBD5E1",
        "shadow_card": "0 12px 32px rgba(0, 0, 0, 0.30)",
        "shadow_msg": "0 4px 16px rgba(0, 0, 0, 0.18)",
        "scroll_track": "#0B101B",
        "scroll_thumb": "#26324B",
        "scroll_thumb_hover": "#38496B",
        "telemetry_bg": "linear-gradient(90deg, rgba(45, 212, 191, 0.09) 0%, rgba(99, 102, 241, 0.09) 100%)",
        "telemetry_badge_bg": "rgba(45, 212, 191, 0.16)",
        "telemetry_badge_text": "#5EEAD4",
        "ra_bg": "#0F172A",
        "ra_bar_bg": "#162036",
        "ra_border": "rgba(99, 102, 241, 0.28)",
        "ra_text": "#E2E8F0",
        "ra_muted": "#94A3B8",
        "ra_line_active": "rgba(99, 102, 241, 0.18)",
        "ra_line_border": "#818CF8",
        "ra_word_active_bg": "#FBBF24",
        "ra_word_active_text": "#0B101B",
        "ra_word_spoken": "#5EEAD4",
    }


def inject_custom_styles(theme_mode: str, output_font_size: int) -> None:
    """Inject dynamic Dark/Light theme CSS and live output font scaling."""
    t = _get_theme_tokens(theme_mode)
    btn_hover_text = "#312E81" if theme_mode == "light" else "#FFFFFF"
    light_theme_overrides = """
        /* Light mode: a paper-like reading surface with crisp, calm controls. */
        :root { color-scheme: light; }
        .main .block-container {
            max-width: 1120px;
            padding-top: 1.6rem;
        }
        [data-testid="stSidebar"] {
            box-shadow: 8px 0 28px rgba(31, 48, 79, 0.06);
            border-right-color: #DDE3EC !important;
        }
        .hero-card {
            border: 1px solid #DCE1F0;
            border-left: 4px solid #5B55D9;
            border-radius: 20px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 16px 40px rgba(31, 48, 79, 0.11);
        }
        .hero-title { font-size: 1.58rem; letter-spacing: -0.035em; }
        .hero-subtitle { font-size: 0.92rem; }
        .hero-icon, .sidebar-brand-icon {
            background: linear-gradient(135deg, #EEF0FF, #E8F6F3);
            border-color: #D9DEF5;
        }
        .grounding-pill {
            background: #E5F4F0;
            border-color: #B8DED4;
            padding: 0.42rem 0.82rem;
        }
        .status-card, .step-card, [data-testid="stChatMessage"] {
            box-shadow: 0 7px 22px rgba(31, 48, 79, 0.07);
        }
        .status-card { border-radius: 16px; }
        .step-card {
            min-height: 152px;
            border-color: #E0E4EC;
            border-top-width: 4px;
            border-radius: 18px;
            padding: 1.15rem 1.2rem;
            background: #FFFFFF;
        }
        .step-card:hover { box-shadow: 0 12px 28px rgba(31, 48, 79, 0.11); }
        .step-num { background: #EEEDFF; color: #4338CA; border-radius: 9px; }
        .step-title { font-size: 0.98rem; }
        .step-desc { font-size: 0.84rem; line-height: 1.55; }
        .role-ai { color: #0F766E; }
        .role-user { color: #4338CA; }
        [data-testid="stChatMessage"]:has(.role-ai) {
            background: #FFFFFF !important;
            border-color: #E0E5EC !important;
            border-left-width: 5px !important;
            border-radius: 18px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 8px 24px rgba(31, 48, 79, 0.075);
        }
        [data-testid="stChatMessage"]:has(.role-user) {
            border-radius: 18px;
            padding: 1.05rem 1.3rem;
        }
        .stButton > button, .stDownloadButton > button {
            min-height: 2.6rem;
            border-color: #DCE2EC !important;
            box-shadow: 0 2px 8px rgba(31, 48, 79, 0.045);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(31, 48, 79, 0.09);
        }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
            outline: 3px solid rgba(79, 70, 229, 0.28);
            outline-offset: 2px;
        }
        .st-key-theme_toggle_btn button {
            background: #FFFFFF !important;
            color: #34415A !important;
            border: 1px solid #D9DFEA !important;
            box-shadow: 0 3px 10px rgba(31, 48, 79, 0.055) !important;
        }
        .st-key-theme_toggle_btn button:hover {
            background: #EEEDFF !important;
            color: #3730A3 !important;
            border-color: #BFC1F0 !important;
            box-shadow: 0 5px 14px rgba(79, 70, 229, 0.12) !important;
            transform: translateY(-1px);
        }
        .st-key-theme_toggle_btn button:focus-visible {
            outline: 3px solid rgba(79, 70, 229, 0.24);
            outline-offset: 2px;
        }
        [data-testid="stFileUploaderDropzone"] {
            min-height: 136px;
            border: 2px dashed #BFC9DF !important;
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            background: rgba(255, 255, 255, 0.9) !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            background: #FFFFFF !important;
            border-color: #7770E9 !important;
            box-shadow: 0 10px 28px rgba(31, 48, 79, 0.10);
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #E9ECFF !important;
        }
        [data-testid="stExpander"] {
            border-radius: 14px !important;
            box-shadow: 0 3px 10px rgba(31, 48, 79, 0.035);
        }
        [data-testid="stExpander"]:hover {
            border-color: #D2D9E8 !important;
        }
        [data-baseweb="select"] > div, [data-testid="stChatInput"] > div {
            border-color: #D1D9E5 !important;
            border-radius: 14px !important;
        }
        [data-baseweb="select"] > div:hover {
            border-color: #AEB9D0 !important;
        }
        [data-testid="stChatInput"] > div:focus-within {
            border-color: #4F46E5 !important;
            box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.13);
        }
        [data-testid="stChatInputSubmitButton"]:hover {
            background: #EEF0FF !important;
            border-radius: 10px;
        }
        [data-testid="stChatInput"] > div {
            min-height: 3.4rem;
            box-shadow: 0 8px 24px rgba(31, 48, 79, 0.09);
        }
        [data-testid="stBottom"] {
            background: rgba(247, 246, 242, 0.95) !important;
            backdrop-filter: blur(12px);
        }
        @media (max-width: 768px) {
            .main .block-container { padding: 1rem 1rem 6rem; }
            .hero-card { padding: 1rem; }
            .hero-title { font-size: 1.25rem; }
            .hero-subtitle { font-size: 0.8rem; }
            .doc-filename { max-width: 220px; }
        }
    """ if theme_mode == "light" else ""

    st.markdown(
        f"""
        <style>
        :root {{
            --bg-canvas: {t["bg_canvas"]};
            --bg-surface: {t["bg_surface"]};
            --bg-elevated: {t["bg_elevated"]};
            --border-subtle: {t["border_subtle"]};
            --border-accent: {t["border_accent"]};
            --text-primary: {t["text_primary"]};
            --text-secondary: {t["text_secondary"]};
            --accent-indigo: {t["accent_indigo"]};
            --accent-indigo-soft: {t["accent_indigo_soft"]};
            --accent-teal: {t["accent_teal"]};
            --accent-amber: {t["accent_amber"]};
            --output-font-size: {int(output_font_size)}px;
        }}

        /* Main app background & typography */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background:
                radial-gradient(ellipse 75% 38% at 50% -6%, {t["bg_radial_1"]}, transparent 70%),
                radial-gradient(ellipse 45% 30% at 92% 8%, {t["bg_radial_2"]}, transparent 65%),
                {t["bg_canvas"]} !important;
            color: {t["text_primary"]} !important;
        }}

        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: {t["text_primary"]} !important;
            fill: {t["text_primary"]} !important;
        }}

        /* Comfortable reading column width */
        .main .block-container {{
            max-width: 980px;
            padding-top: 1.2rem;
            padding-bottom: 5.5rem;
        }}

        /* Hide noisy chrome while keeping sidebar toggle */
        #MainMenu, footer {{
            visibility: hidden;
        }}
        [data-testid="stDeployButton"] {{
            display: none;
        }}

        /* Text & labels */
        .stMarkdown, .stMarkdown p, .stMarkdown li, label,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"] p,
        [data-testid="stSpinner"] p {{
            color: {t["text_primary"]};
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {t["text_secondary"]} !important;
        }}

        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {t["bg_sidebar"]} 0%, {t["bg_sidebar_end"]} 100%) !important;
            border-right: 1px solid {t["border_subtle"]} !important;
        }}
        [data-testid="stSidebar"] .block-container {{
            padding-top: 1.4rem;
        }}
        [data-testid="stSidebar"] label p,
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] [data-testid="stTickBarMin"],
        [data-testid="stSidebar"] [data-testid="stTickBarMax"],
        [data-testid="stSidebar"] [data-testid="stThumbValue"] {{
            color: {t["text_primary"]} !important;
        }}

        .sidebar-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.25rem 0 0.9rem 0;
            border-bottom: 1px solid {t["border_subtle"]};
            margin-bottom: 1rem;
        }}
        .sidebar-brand-icon {{
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.24), rgba(45, 212, 191, 0.18));
            border: 1px solid {t["border_accent"]};
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.05rem;
        }}
        .sidebar-brand-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {t["text_primary"]};
            line-height: 1.2;
        }}
        .sidebar-brand-sub {{
            font-size: 0.74rem;
            color: {t["text_secondary"]};
        }}

        .sidebar-section-label {{
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {t["text_secondary"]};
            margin: 0.9rem 0 0.45rem 0;
        }}

        .status-card {{
            background: {t["bg_card_alpha"]};
            border: 1px solid {t["border_subtle"]};
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.75rem;
            box-shadow: {t["shadow_msg"]};
        }}
        .status-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.82rem;
            color: {t["text_secondary"]};
            padding: 0.22rem 0;
        }}
        .status-row strong {{
            color: {t["text_primary"]};
            font-weight: 600;
        }}
        .status-dot {{
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 999px;
            margin-right: 0.45rem;
        }}
        .dot-ready {{
            background: {t["accent_teal"]};
            box-shadow: 0 0 8px rgba(45, 212, 191, 0.55);
        }}
        .dot-warn {{
            background: {t["accent_amber"]};
            box-shadow: 0 0 8px rgba(251, 191, 36, 0.5);
        }}

        /* Hero Header */
        .hero-card {{
            background: {t["bg_hero"]};
            border: 1px solid {t["border_accent"]};
            border-radius: 16px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.85rem;
            box-shadow: {t["shadow_card"]};
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.9rem;
        }}
        .hero-left {{
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }}
        .hero-icon {{
            width: 44px;
            height: 44px;
            border-radius: 13px;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.25), rgba(45, 212, 191, 0.18));
            border: 1px solid {t["border_accent"]};
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.35rem;
            flex-shrink: 0;
        }}
        .hero-title {{
            margin: 0;
            font-size: 1.44rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {t["text_primary"]};
        }}
        .hero-subtitle {{
            margin: 0.15rem 0 0 0;
            font-size: 0.88rem;
            color: {t["text_secondary"]};
        }}
        .grounding-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.35rem 0.74rem;
            border-radius: 999px;
            background: {t["pill_ground_bg"]};
            border: 1px solid {t["pill_ground_border"]};
            color: {t["pill_ground_text"]};
            font-size: 0.77rem;
            font-weight: 600;
            white-space: nowrap;
        }}

        /* Workspace control strip (PDF History + Font Size) */
        .control-panel-label {{
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: {t["text_secondary"]};
            margin-bottom: 0.28rem;
        }}
        .history-count-badge {{
            display: inline-flex;
            align-items: center;
            padding: 0.12rem 0.52rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            background: rgba(99, 102, 241, 0.15);
            border: 1px solid {t["border_accent"]};
            color: {t["accent_indigo_soft"]};
            margin-left: 0.35rem;
        }}

        /* Selectbox & dropdown popover colors */
        [data-baseweb="select"] > div {{
            background-color: {t["bg_input"]} !important;
            border: 1px solid {t["border_subtle"]} !important;
            border-radius: 10px !important;
            color: {t["text_primary"]} !important;
            box-shadow: {t["shadow_msg"]};
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] svg {{
            color: {t["text_primary"]} !important;
            fill: {t["text_primary"]} !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {t["bg_surface"]} !important;
            border: 1px solid {t["border_subtle"]} !important;
            color: {t["text_primary"]} !important;
        }}
        ul[role="listbox"] li,
        [role="option"] {{
            background-color: {t["bg_surface"]} !important;
            color: {t["text_primary"]} !important;
        }}
        ul[role="listbox"] li:hover,
        [role="option"]:hover {{
            background-color: {t["bg_btn_hover"]} !important;
        }}

        /* Slider styling across Dark & Light */
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSlider"] [data-testid="stThumbValue"] {{
            color: {t["text_secondary"]} !important;
        }}
        [data-baseweb="slider"] div[role="slider"] {{
            background-color: {t["accent_indigo"]} !important;
            border-color: {t["accent_indigo"]} !important;
        }}

        /* File uploader polish */
        [data-testid="stFileUploaderDropzone"] {{
            background: {t["bg_card_alpha"]} !important;
            border: 1.5px dashed {t["border_accent"]} !important;
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            box-shadow: {t["shadow_msg"]};
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {t["accent_indigo"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] div,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploader"] small {{
            color: {t["text_primary"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background: {t["bg_uploader_btn"]} !important;
            color: {t["text_primary"]} !important;
            border: 1px solid {t["border_accent"]} !important;
            border-radius: 9px !important;
        }}
        [data-testid="stFileUploaderDropzone"] svg {{
            fill: {t["accent_indigo"]} !important;
            color: {t["accent_indigo"]} !important;
        }}

        /* Active document telemetry bar */
        .doc-telemetry {{
            background: {t["telemetry_bg"]};
            border: 1px solid {t["pill_ground_border"]};
            border-radius: 14px;
            padding: 0.85rem 1.15rem;
            margin: 0.5rem 0 1.05rem 0;
            box-shadow: {t["shadow_msg"]};
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.8rem;
        }}
        .doc-name-wrap {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            min-width: 0;
        }}
        .doc-badge {{
            padding: 0.22rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            background: {t["telemetry_badge_bg"]};
            color: {t["telemetry_badge_text"]};
            border: 1px solid {t["pill_ground_border"]};
        }}
        .doc-filename {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {t["text_primary"]};
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            max-width: 360px;
        }}
        .doc-metrics {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            flex-wrap: wrap;
        }}
        .metric-chip {{
            background: {t["bg_chip"]};
            border: 1px solid {t["border_subtle"]};
            border-radius: 8px;
            padding: 0.28rem 0.62rem;
            font-size: 0.78rem;
            color: {t["text_secondary"]};
        }}
        .metric-chip strong {{
            color: {t["text_primary"]};
            font-weight: 600;
        }}

        /* Empty onboarding workflow */
        .onboarding-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.85rem 0 1.05rem 0;
        }}
        @media (max-width: 768px) {{
            .onboarding-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .step-card {{
            background: {t["bg_card_alpha"]};
            border: 1px solid {t["border_subtle"]};
            border-top: 3px solid {t["accent_indigo"]};
            border-radius: 14px;
            padding: 1rem 1.05rem;
            box-shadow: {t["shadow_msg"]};
            transition: transform 0.18s ease, border-color 0.18s ease;
        }}
        .step-card:hover {{
            transform: translateY(-2px);
            border-color: {t["border_accent"]};
        }}
        .step-num {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            border-radius: 8px;
            background: rgba(99, 102, 241, 0.18);
            color: {t["accent_indigo_soft"]};
            font-size: 0.76rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
        }}
        .step-title {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {t["text_primary"]};
            margin-bottom: 0.25rem;
        }}
        .step-desc {{
            font-size: 0.8rem;
            color: {t["text_secondary"]};
            line-height: 1.45;
        }}

        /* Suggested prompt heading */
        .prompts-label {{
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: {t["text_secondary"]};
            margin: 0.3rem 0 0.55rem 0;
        }}

        /* Buttons */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            border: 1px solid {t["border_subtle"]} !important;
            background: {t["bg_btn"]} !important;
            color: {t["text_primary"]} !important;
            font-weight: 500;
            box-shadow: {t["shadow_msg"]};
            transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.15s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: {t["accent_indigo"]} !important;
            background: {t["bg_btn_hover"]} !important;
            color: {btn_hover_text} !important;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
            border-color: rgba(129, 140, 248, 0.55) !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #7477F5 0%, #5B53EB 100%) !important;
            color: #FFFFFF !important;
        }}

        /* Chat messages — distinct User vs Assistant cards */
        [data-testid="stChatMessage"]:has(.role-user) {{
            background: {t["bg_user_msg"]} !important;
            border: 1px solid {t["border_user_msg"]} !important;
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.85rem;
            box-shadow: {t["shadow_msg"]};
        }}
        [data-testid="stChatMessage"]:has(.role-ai) {{
            background: {t["bg_ai_msg"]} !important;
            border: 1px solid {t["border_ai_msg"]} !important;
            border-left: 4px solid {t["accent_teal"]} !important;
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.95rem;
            box-shadow: {t["shadow_msg"]};
        }}

        .role-label {{
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }}
        .role-user {{
            color: {t["accent_indigo_soft"]};
        }}
        .role-ai {{
            color: {t["accent_teal"]};
        }}

        /* Dynamic output font sizing controlled by the Output Font Size slider */
        [data-testid="stChatMessage"]:has(.role-ai) [data-testid="stMarkdownContainer"] p,
        [data-testid="stChatMessage"]:has(.role-ai) [data-testid="stMarkdownContainer"] li,
        [data-testid="stChatMessage"]:has(.role-ai) [data-testid="stMarkdownContainer"] td,
        [data-testid="stChatMessage"]:has(.role-ai) [data-testid="stMarkdownContainer"] th,
        [data-testid="stChatMessage"]:has(.role-ai) [data-testid="stMarkdownContainer"] blockquote {{
            font-size: var(--output-font-size) !important;
            line-height: 1.65 !important;
            color: {t["text_primary"]} !important;
        }}
        [data-testid="stChatMessage"]:has(.role-ai) .excerpt-body {{
            font-size: max(12px, calc(var(--output-font-size) - 1px)) !important;
            line-height: 1.55 !important;
        }}

        /* Citation pills */
        .citations-wrap {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            margin-top: 0.65rem;
            padding-top: 0.55rem;
            border-top: 1px solid {t["border_subtle"]};
        }}
        .citations-title {{
            font-size: 0.75rem;
            font-weight: 600;
            color: {t["text_secondary"]};
            margin-right: 0.2rem;
        }}
        .citation-pill {{
            display: inline-flex;
            align-items: center;
            padding: 0.18rem 0.56rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: {t["pill_cite_bg"]};
            border: 1px solid {t["pill_cite_border"]};
            color: {t["pill_cite_text"]};
        }}
        .guard-pill {{
            display: inline-flex;
            align-items: center;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: {t["pill_guard_bg"]};
            border: 1px solid {t["pill_guard_border"]};
            color: {t["pill_guard_text"]};
        }}

        /* Expanders & Excerpt preview cards */
        [data-testid="stExpander"] {{
            background: {t["bg_elevated"]} !important;
            border: 1px solid {t["border_subtle"]} !important;
            border-radius: 10px !important;
            margin-top: 0.45rem;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary svg {{
            color: {t["text_primary"]} !important;
            fill: {t["text_primary"]} !important;
        }}
        .excerpt-card {{
            background: {t["bg_excerpt"]};
            border: 1px solid {t["border_subtle"]};
            border-left: 3px solid {t["accent_indigo"]};
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.55rem;
        }}
        .excerpt-meta {{
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            font-weight: 600;
            color: {t["accent_indigo_soft"]};
            margin-bottom: 0.35rem;
        }}
        .excerpt-body {{
            color: {t["text_excerpt"]};
            white-space: pre-wrap;
        }}

        /* Alerts in both modes */
        [data-testid="stAlert"] {{
            background: {t["bg_surface"]} !important;
            border: 1px solid {t["border_subtle"]} !important;
            color: {t["text_primary"]} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stAlert"] p {{
            color: {t["text_primary"]} !important;
        }}

        /* Bottom chat input bar */
        [data-testid="stBottom"], [data-testid="stBottom"] > div {{
            background: {t["bg_canvas"]} !important;
            border-top: 1px solid {t["border_subtle"]};
        }}
        [data-testid="stChatInput"] > div {{
            background: {t["bg_input"]} !important;
            border: 1.5px solid {t["border_accent"]} !important;
            border-radius: 14px;
            box-shadow: {t["shadow_msg"]};
        }}
        [data-testid="stChatInput"] textarea {{
            color: {t["text_primary"]} !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {t["text_secondary"]} !important;
        }}
        [data-testid="stChatInputSubmitButton"] svg {{
            fill: {t["accent_indigo"]} !important;
            color: {t["accent_indigo"]} !important;
        }}
        [data-testid="stChatInput"] > div:focus-within {{
            border-color: {t["accent_indigo"]} !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.22);
        }}

        /* Scrollbars */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: {t["scroll_track"]};
        }}
        ::-webkit-scrollbar-thumb {{
            background: {t["scroll_thumb"]};
            border-radius: 999px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: {t["scroll_thumb_hover"]};
        }}
        {light_theme_overrides}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    defaults: Dict[str, Any] = {
        "chat_history": [],
        "chat_histories_by_hash": {},
        "pdf_hash": None,
        "pdf_name": None,
        "total_pages": 0,
        "total_chunks": 0,
        "faiss_index": None,
        "chunks": [],
        "use_sample_pdf": False,
        "is_cached_index": False,
        "pending_question": None,
        "theme_mode": "dark",
        "output_font_size": 15,
        "last_uploader_key": None,
        "selected_history_hash": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_pdf_state() -> None:
    """Clear active PDF and index state when no valid PDF is loaded."""
    st.session_state.pdf_hash = None
    st.session_state.pdf_name = None
    st.session_state.total_pages = 0
    st.session_state.total_chunks = 0
    st.session_state.faiss_index = None
    st.session_state.chunks = []
    st.session_state.is_cached_index = False


def format_sources(pages: List[int]) -> str:
    """Format unique page numbers into a clean citation string."""
    if not pages:
        return ""
    if len(pages) == 1:
        return f"Page {pages[0]}"
    return "Pages " + ", ".join(str(p) for p in pages)


def _is_key_configured(value: str, placeholders: tuple[str, ...]) -> bool:
    """Return True if an API key is present and not a template placeholder."""
    cleaned = (value or "").strip()
    return bool(cleaned) and cleaned not in placeholders


def _save_active_chat_for_hash() -> None:
    """Persist the current PDF's chat history in session memory before switching."""
    active_hash = st.session_state.pdf_hash
    if active_hash:
        st.session_state.chat_histories_by_hash[active_hash] = list(
            st.session_state.chat_history
        )


def _activate_cached_pdf(pdf_hash: str) -> bool:
    """Load an indexed PDF from disk vector store and switch active state to it."""
    cached = load_vector_store(VECTOR_STORE_DIR, pdf_hash)
    if cached is None:
        return False

    if st.session_state.pdf_hash != pdf_hash:
        _save_active_chat_for_hash()
        st.session_state.chat_history = list(
            st.session_state.chat_histories_by_hash.get(pdf_hash, [])
        )

    index, chunks, total_pages, source_name = cached
    st.session_state.pdf_hash = pdf_hash
    st.session_state.pdf_name = source_name
    st.session_state.total_pages = total_pages
    st.session_state.total_chunks = len(chunks)
    st.session_state.faiss_index = index
    st.session_state.chunks = chunks
    st.session_state.is_cached_index = True
    st.session_state.selected_history_hash = pdf_hash
    return True


def get_uploaded_pdf_history() -> List[Dict[str, Any]]:
    """
    Scan persisted vector stores on disk to list every uploaded PDF so far,
    ordered from most recently indexed to oldest.
    """
    if not VECTOR_STORE_DIR.exists():
        return []

    records: List[Dict[str, Any]] = []
    for entry in VECTOR_STORE_DIR.iterdir():
        if not entry.is_dir():
            continue
        meta_path = entry / "metadata.json"
        index_path = entry / "index.faiss"
        if not meta_path.exists() or not index_path.exists():
            continue
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            records.append(
                {
                    "pdf_hash": entry.name,
                    "source_name": str(payload.get("source_name") or f"{entry.name}.pdf"),
                    "total_pages": int(payload.get("total_pages", 0)),
                    "total_chunks": len(payload.get("chunks") or []),
                    "mtime": meta_path.stat().st_mtime,
                }
            )
        except Exception:
            continue

    records.sort(key=lambda item: item["mtime"], reverse=True)
    return records


def _build_markdown_transcript(pdf_name: Optional[str], history: List[Dict[str, Any]]) -> str:
    """Serialize the current chat session into a clean Markdown study transcript."""
    lines = [
        "# PDF Intelligence AI — Q&A Transcript",
        f"**Document:** {pdf_name or 'Unknown PDF'}",
        "",
        "---",
        "",
    ]
    for idx, entry in enumerate(history, start=1):
        lines.append(f"### Q{idx}. {entry['question']}")
        lines.append("")
        lines.append(entry["answer"])
        sources = entry.get("sources") or []
        if sources:
            lines.append("")
            lines.append(f"**Sources:** {format_sources(sources)}")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def _prepare_read_aloud_lines(text: str, max_line_chars: int = 88) -> List[str]:
    """Strip light Markdown formatting and wrap text into clean readable lines."""
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_`~]+", "", cleaned)

    lines: List[str] = []
    for raw_line in cleaned.splitlines():
        stripped = re.sub(r"^\s*#{1,6}\s+", "", raw_line).strip()
        stripped = re.sub(r"^\s*[-•●▪◦]\s+", "", stripped)
        if not stripped:
            continue
        wrapped = textwrap.wrap(
            stripped,
            width=max_line_chars,
            break_long_words=False,
            break_on_hyphens=False,
        )
        lines.extend(wrapped or [stripped])
    return lines


def render_read_aloud_player(
    answer_text: str,
    msg_idx: int,
    theme_mode: str,
    output_font_size: int,
) -> None:
    """
    Render an interactive Web Speech API Read-Aloud player with simultaneous
    line-by-line and word-by-word highlighting synced to playback.
    """
    lines = _prepare_read_aloud_lines(answer_text)
    if not lines:
        return

    t = _get_theme_tokens(theme_mode)
    safe_lines_json = json.dumps(lines, ensure_ascii=False).replace("</", "<\\/")
    font_px = max(13, min(int(output_font_size), 24))
    estimated_text_h = min(260, max(92, len(lines) * int(font_px * 1.95) + 28))
    iframe_height = estimated_text_h + 98

    component_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: transparent;
            color: {t["ra_text"]};
            overflow: hidden;
        }}
        .ra-shell {{
            background: {t["ra_bg"]};
            border: 1px solid {t["ra_border"]};
            border-radius: 12px;
            overflow: hidden;
        }}
        .ra-controls {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 9px 12px;
            background: {t["ra_bar_bg"]};
            border-bottom: 1px solid {t["ra_border"]};
        }}
        .ra-btn-group {{
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .ra-btn {{
            appearance: none;
            border: 1px solid {t["ra_border"]};
            background: {t["bg_btn"]};
            color: {t["ra_text"]};
            border-radius: 8px;
            padding: 5px 11px;
            font-size: 12.5px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.12s ease, border-color 0.15s ease, background 0.15s ease;
        }}
        .ra-btn:hover:not(:disabled) {{
            border-color: {t["accent_indigo"]};
            transform: translateY(-1px);
        }}
        .ra-btn:disabled {{
            opacity: 0.45;
            cursor: not-allowed;
        }}
        .ra-btn-primary {{
            background: {t["accent_indigo"]};
            border-color: {t["accent_indigo"]};
            color: #FFFFFF;
        }}
        .ra-selects {{
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
        }}
        .ra-select {{
            border: 1px solid {t["ra_border"]};
            background: {t["bg_btn"]};
            color: {t["ra_text"]};
            border-radius: 8px;
            padding: 4px 8px;
            font-size: 12px;
            max-width: 170px;
        }}
        .ra-status {{
            font-size: 11.5px;
            font-weight: 600;
            color: {t["ra_muted"]};
        }}
        .ra-progress-track {{
            width: 100%;
            height: 3px;
            background: {t["ra_border"]};
        }}
        .ra-progress-fill {{
            height: 100%;
            width: 0%;
            background: linear-gradient(90deg, {t["accent_indigo"]}, {t["accent_teal"]});
            transition: width 0.2s ease;
        }}
        .ra-text-box {{
            padding: 10px 12px;
            max-height: {estimated_text_h}px;
            overflow-y: auto;
            font-size: {font_px}px;
            line-height: 1.72;
        }}
        .ra-line {{
            padding: 4px 8px;
            margin: 2px 0;
            border-radius: 7px;
            border-left: 3px solid transparent;
            cursor: pointer;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .ra-line:hover {{
            background: {t["ra_line_active"]};
        }}
        .ra-line.active-line {{
            background: {t["ra_line_active"]};
            border-left-color: {t["ra_line_border"]};
        }}
        .ra-line.spoken-line {{
            opacity: 0.85;
        }}
        .ra-word {{
            display: inline-block;
            padding: 0 2px;
            border-radius: 4px;
            transition: background-color 0.08s ease, color 0.08s ease;
        }}
        .ra-word.spoken-word {{
            color: {t["ra_word_spoken"]};
        }}
        .ra-word.active-word {{
            background: {t["ra_word_active_bg"]};
            color: {t["ra_word_active_text"]} !important;
            font-weight: 700;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.18);
        }}
    </style>
    </head>
    <body>
    <div class="ra-shell" id="ra-root-{msg_idx}">
        <div class="ra-controls">
            <div class="ra-btn-group">
                <button class="ra-btn ra-btn-primary" id="playBtn">▶ Play</button>
                <button class="ra-btn" id="pauseBtn" disabled>⏸ Pause</button>
                <button class="ra-btn" id="stopBtn" disabled>⏹ Stop</button>
                <span class="ra-status" id="statusLabel">Click Play or any line</span>
            </div>
            <div class="ra-selects">
                <select class="ra-select" id="rateSelect" title="Playback Speed">
                    <option value="0.85">0.85x</option>
                    <option value="1" selected>1.0x</option>
                    <option value="1.25">1.25x</option>
                    <option value="1.5">1.5x</option>
                    <option value="1.75">1.75x</option>
                </select>
                <select class="ra-select" id="voiceSelect" title="Voice"></select>
            </div>
        </div>
        <div class="ra-progress-track"><div class="ra-progress-fill" id="progressFill"></div></div>
        <div class="ra-text-box" id="textBox"></div>
    </div>

    <script>
    (function() {{
        const lines = {safe_lines_json};
        const synth = window.speechSynthesis;
        const playBtn = document.getElementById("playBtn");
        const pauseBtn = document.getElementById("pauseBtn");
        const stopBtn = document.getElementById("stopBtn");
        const rateSelect = document.getElementById("rateSelect");
        const voiceSelect = document.getElementById("voiceSelect");
        const statusLabel = document.getElementById("statusLabel");
        const progressFill = document.getElementById("progressFill");
        const textBox = document.getElementById("textBox");

        let voices = [];
        let lineEls = [];
        let lineWordMaps = [];
        let totalWords = 0;

        let isPlaying = false;
        let isPaused = false;
        let stopRequested = false;
        let currentLineIdx = 0;
        let currentWordIdx = 0;
        let fallbackTimer = null;
        let sawBoundary = false;

        function buildDOM() {{
            textBox.innerHTML = "";
            lineEls = [];
            lineWordMaps = [];
            totalWords = 0;

            lines.forEach((lineText, lIdx) => {{
                const lineDiv = document.createElement("div");
                lineDiv.className = "ra-line";
                lineDiv.dataset.line = String(lIdx);

                const tokens = [];
                const regex = /\\S+/g;
                let match;
                while ((match = regex.exec(lineText)) !== null) {{
                    const wIdx = tokens.length;
                    const span = document.createElement("span");
                    span.className = "ra-word";
                    span.textContent = match[0];
                    span.addEventListener("click", (ev) => {{
                        ev.stopPropagation();
                        startFrom(lIdx, wIdx);
                    }});
                    lineDiv.appendChild(span);
                    lineDiv.appendChild(document.createTextNode(" "));
                    tokens.push({{
                        text: match[0],
                        start: match.index,
                        end: match.index + match[0].length,
                        el: span,
                        globalIdx: totalWords++
                    }});
                }}

                lineDiv.addEventListener("click", () => startFrom(lIdx, 0));
                textBox.appendChild(lineDiv);
                lineEls.push(lineDiv);
                lineWordMaps.push(tokens);
            }});
        }}

        function populateVoices() {{
            if (!synth) return;
            voices = synth.getVoices() || [];
            const prev = voiceSelect.value;
            voiceSelect.innerHTML = "";
            if (!voices.length) {{
                const opt = document.createElement("option");
                opt.value = "";
                opt.textContent = "Default Voice";
                voiceSelect.appendChild(opt);
                return;
            }}
            const sorted = [...voices].sort((a, b) => {{
                const aEn = a.lang.toLowerCase().startsWith("en") ? 0 : 1;
                const bEn = b.lang.toLowerCase().startsWith("en") ? 0 : 1;
                return aEn - bEn;
            }});
            sorted.forEach((v) => {{
                const opt = document.createElement("option");
                opt.value = v.name;
                opt.textContent = v.name.replace(/Microsoft |Google /g, "") + " (" + v.lang + ")";
                voiceSelect.appendChild(opt);
            }});
            if (prev) voiceSelect.value = prev;
        }}

        function clearFallbackTimer() {{
            if (fallbackTimer) {{
                clearTimeout(fallbackTimer);
                fallbackTimer = null;
            }}
        }}

        function resetHighlights() {{
            lineEls.forEach((el) => el.classList.remove("active-line", "spoken-line"));
            lineWordMaps.forEach((words) => {{
                words.forEach((w) => w.el.classList.remove("active-word", "spoken-word"));
            }});
            progressFill.style.width = "0%";
        }}

        function highlightPosition(lIdx, wIdx) {{
            currentLineIdx = lIdx;
            currentWordIdx = wIdx;

            lineEls.forEach((el, idx) => {{
                el.classList.toggle("active-line", idx === lIdx);
                el.classList.toggle("spoken-line", idx < lIdx);
            }});

            if (lineEls[lIdx]) {{
                lineEls[lIdx].scrollIntoView({{ block: "nearest", behavior: "smooth" }});
            }}

            lineWordMaps.forEach((words, idx) => {{
                words.forEach((w, j) => {{
                    const isActive = idx === lIdx && j === wIdx;
                    const isSpoken = idx < lIdx || (idx === lIdx && j < wIdx);
                    w.el.classList.toggle("active-word", isActive);
                    w.el.classList.toggle("spoken-word", isSpoken);
                }});
            }});

            const activeToken = (lineWordMaps[lIdx] || [])[wIdx];
            if (activeToken && totalWords > 0) {{
                const pct = Math.min(100, Math.round(((activeToken.globalIdx + 1) / totalWords) * 100));
                progressFill.style.width = pct + "%";
            }}
            statusLabel.textContent = "Line " + (lIdx + 1) + " of " + lines.length;
        }}

        function updateButtons() {{
            playBtn.disabled = isPlaying && !isPaused;
            playBtn.textContent = isPaused ? "▶ Resume" : "▶ Play";
            pauseBtn.disabled = !isPlaying || isPaused;
            stopBtn.disabled = !isPlaying && !isPaused;
        }}

        function stopPlayback(resetUI = true) {{
            stopRequested = true;
            isPlaying = false;
            isPaused = false;
            clearFallbackTimer();
            if (synth) synth.cancel();
            if (resetUI) {{
                resetHighlights();
                statusLabel.textContent = "Click Play or any line";
            }}
            updateButtons();
        }}

        function runFallbackWordTimer(lIdx, wIdx, startWordIdx) {{
            clearFallbackTimer();
            if (!isPlaying || isPaused || stopRequested || sawBoundary) return;
            const words = lineWordMaps[lIdx] || [];
            if (wIdx >= words.length) return;
            highlightPosition(lIdx, wIdx);
            const rate = parseFloat(rateSelect.value || "1") || 1;
            const wordLen = words[wIdx].text.length;
            const ms = Math.max(150, Math.round(((wordLen * 48) + 140) / rate));
            fallbackTimer = setTimeout(() => {{
                if (!sawBoundary && isPlaying && !isPaused && !stopRequested) {{
                    runFallbackWordTimer(lIdx, wIdx + 1, startWordIdx);
                }}
            }}, ms);
        }}

        function speakLine(lIdx, startWordIdx = 0) {{
            if (stopRequested || lIdx >= lines.length) {{
                if (!stopRequested) {{
                    isPlaying = false;
                    isPaused = false;
                    clearFallbackTimer();
                    progressFill.style.width = "100%";
                    lineEls.forEach((el) => {{
                        el.classList.remove("active-line");
                        el.classList.add("spoken-line");
                    }});
                    lineWordMaps.forEach((words) => {{
                        words.forEach((w) => {{
                            w.el.classList.remove("active-word");
                            w.el.classList.add("spoken-word");
                        }});
                    }});
                    statusLabel.textContent = "Finished";
                    updateButtons();
                }}
                return;
            }}

            const words = lineWordMaps[lIdx] || [];
            if (!words.length || startWordIdx >= words.length) {{
                speakLine(lIdx + 1, 0);
                return;
            }}

            const lineText = lines[lIdx];
            const sliceOffset = words[startWordIdx].start;
            const speakText = lineText.slice(sliceOffset);

            const utter = new SpeechSynthesisUtterance(speakText);
            utter.rate = parseFloat(rateSelect.value || "1") || 1;
            const chosenVoice = voices.find((v) => v.name === voiceSelect.value);
            if (chosenVoice) utter.voice = chosenVoice;

            sawBoundary = false;

            utter.onstart = () => {{
                if (stopRequested) return;
                highlightPosition(lIdx, startWordIdx);
                fallbackTimer = setTimeout(() => {{
                    if (!sawBoundary && isPlaying && !isPaused && !stopRequested) {{
                        runFallbackWordTimer(lIdx, startWordIdx + 1, startWordIdx);
                    }}
                }}, 320);
            }};

            utter.onboundary = (event) => {{
                if (stopRequested || !isPlaying) return;
                if (typeof event.charIndex === "number") {{
                    sawBoundary = true;
                    clearFallbackTimer();
                    const absChar = sliceOffset + event.charIndex;
                    let matched = startWordIdx;
                    for (let j = startWordIdx; j < words.length; j++) {{
                        if (absChar >= words[j].start && absChar <= words[j].end) {{
                            matched = j;
                            break;
                        }}
                        if (absChar < words[j].start) {{
                            matched = Math.max(startWordIdx, j - 1);
                            break;
                        }}
                        matched = j;
                    }}
                    highlightPosition(lIdx, matched);
                }}
            }};

            utter.onend = () => {{
                clearFallbackTimer();
                if (stopRequested || isPaused) return;
                speakLine(lIdx + 1, 0);
            }};

            utter.onerror = () => {{
                clearFallbackTimer();
                if (stopRequested) return;
                isPlaying = false;
                isPaused = false;
                statusLabel.textContent = "Speech unavailable";
                updateButtons();
            }};

            synth.speak(utter);
        }}

        function startFrom(lIdx, wIdx) {{
            if (!synth) {{
                statusLabel.textContent = "Speech API unsupported";
                return;
            }}
            stopRequested = true;
            clearFallbackTimer();
            synth.cancel();

            setTimeout(() => {{
                stopRequested = false;
                isPlaying = true;
                isPaused = false;
                updateButtons();
                speakLine(lIdx, wIdx);
            }}, 40);
        }}

        playBtn.addEventListener("click", () => {{
            if (!synth) {{
                statusLabel.textContent = "Speech API unsupported";
                return;
            }}
            if (isPaused) {{
                isPaused = false;
                updateButtons();
                synth.resume();
                if (!sawBoundary) {{
                    runFallbackWordTimer(currentLineIdx, currentWordIdx + 1, currentWordIdx);
                }}
                return;
            }}
            startFrom(0, 0);
        }});

        pauseBtn.addEventListener("click", () => {{
            if (!isPlaying || isPaused || !synth) return;
            isPaused = true;
            clearFallbackTimer();
            synth.pause();
            statusLabel.textContent = "Paused (Line " + (currentLineIdx + 1) + ")";
            updateButtons();
        }});

        stopBtn.addEventListener("click", () => stopPlayback(true));

        rateSelect.addEventListener("change", () => {{
            if (isPlaying && !isPaused) {{
                startFrom(currentLineIdx, currentWordIdx);
            }}
        }});

        buildDOM();
        populateVoices();
        if (synth && typeof synth.onvoiceschanged !== "undefined") {{
            synth.onvoiceschanged = populateVoices;
        }}
        window.addEventListener("beforeunload", () => {{
            if (synth) synth.cancel();
        }});
    }})();
    </script>
    </body>
    </html>
    """
    st.iframe(component_html, height=iframe_height)


def process_uploaded_pdf(pdf_bytes: bytes, file_name: str) -> None:
    """Extract, chunk, embed, and index an uploaded PDF once per unique document."""
    pdf_hash = get_pdf_hash(pdf_bytes)

    # Skip reprocessing if the same PDF is already active in session
    if st.session_state.pdf_hash == pdf_hash and st.session_state.faiss_index is not None:
        return

    # Save previous PDF's chat before switching
    _save_active_chat_for_hash()

    # Check if a cached vector store already exists on disk for this PDF
    if _activate_cached_pdf(pdf_hash):
        return

    with st.spinner("Extracting text and chunking PDF..."):
        pages, total_pages = extract_pages_from_pdf(pdf_bytes, source_name=file_name)
        if total_pages > 120:
            chunks = chunk_pages(pages, chunk_size=1800, chunk_overlap=250)
        else:
            chunks = chunk_pages(pages, chunk_size=1000, chunk_overlap=200)

    cfg = get_config()
    client = create_gemini_client()

    progress_state = {"pct": 0.0}
    total_chunks = len(chunks)
    progress_bar = st.progress(
        0.0, text=f"Generating embeddings for {total_chunks} PDF chunks..."
    )

    def _on_progress(pct: float) -> None:
        progress_state["pct"] = pct
        progress_bar.progress(
            pct, text=f"Generating embeddings... {int(pct * 100)}% ({total_chunks} chunks)"
        )

    def _on_status(msg: str) -> None:
        progress_bar.progress(progress_state["pct"], text=msg)

    try:
        embeddings = generate_embeddings(
            texts=[c["text"] for c in chunks],
            client=client,
            model=cfg["embedding_model"],
            task_type="RETRIEVAL_DOCUMENT",
            progress_callback=_on_progress,
            status_callback=_on_status,
        )
    finally:
        progress_bar.empty()

    with st.spinner("Building FAISS vector index..."):
        index = build_faiss_index(embeddings)
        save_vector_store(
            store_dir=VECTOR_STORE_DIR,
            pdf_hash=pdf_hash,
            index=index,
            chunks=chunks,
            total_pages=total_pages,
            source_name=file_name,
        )

    st.session_state.pdf_hash = pdf_hash
    st.session_state.pdf_name = file_name
    st.session_state.total_pages = total_pages
    st.session_state.total_chunks = len(chunks)
    st.session_state.faiss_index = index
    st.session_state.chunks = chunks
    st.session_state.chat_history = list(
        st.session_state.chat_histories_by_hash.get(pdf_hash, [])
    )
    st.session_state.is_cached_index = False
    st.session_state.selected_history_hash = pdf_hash


def render_hero_header() -> None:
    """Render the top studio banner with a clickable Dark / Light mode toggle button."""
    is_dark = st.session_state.theme_mode == "dark"
    toggle_label = "☀️ Light Mode" if is_dark else "🌙 Dark Mode"

    col_title, col_toggle = st.columns([4.6, 1.15], vertical_alignment="center")
    with col_title:
        st.markdown(
            """
            <div class="hero-card" style="margin-bottom: 0;">
                <div class="hero-left">
                    <div class="hero-icon">📘</div>
                    <div>
                        <h1 class="hero-title">PDF Intelligence AI</h1>
                        <p class="hero-subtitle">
                            Deep-focus document workspace · If the PDF doesn't say it, the AI won't invent it.
                        </p>
                    </div>
                </div>
                <div class="grounding-pill">
                    <span>●</span> Strict PDF Grounding · Temp 0.0
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_toggle:
        if st.button(
            toggle_label,
            key="theme_toggle_btn",
            use_container_width=True,
            help="Switch between Dark and Light color palettes",
        ):
            st.session_state.theme_mode = "light" if is_dark else "dark"
            st.rerun()

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)


def render_workspace_controls(pdf_history: List[Dict[str, Any]]) -> None:
    """Render the Uploaded PDFs History dropdown (with total count) and Output Font Size slider."""
    col_hist, col_font = st.columns([1.45, 1.0], gap="medium")

    with col_hist:
        total_uploaded = len(pdf_history)
        st.markdown(
            f'<div class="control-panel-label">Uploaded PDFs History '
            f'<span class="history-count-badge">{total_uploaded} uploaded</span></div>',
            unsafe_allow_html=True,
        )

        if not pdf_history:
            st.selectbox(
                "Uploaded PDFs",
                options=["No PDFs uploaded yet"],
                index=0,
                disabled=True,
                label_visibility="collapsed",
                key="pdf_history_empty_select",
            )
        else:
            name_counts: Dict[str, int] = {}
            for item in pdf_history:
                name_counts[item["source_name"]] = name_counts.get(item["source_name"], 0) + 1

            labels: Dict[str, str] = {}
            hash_options: List[str] = []
            for item in pdf_history:
                h = item["pdf_hash"]
                hash_options.append(h)
                suffix = f" · #{h[:6]}" if name_counts[item["source_name"]] > 1 else ""
                labels[h] = (
                    f"{item['source_name']}{suffix} "
                    f"({item['total_pages']}p · {item['total_chunks']} chunks)"
                )

            placeholder_key = "__none__"
            options = [placeholder_key] + hash_options
            current_hash = st.session_state.pdf_hash
            default_idx = options.index(current_hash) if current_hash in options else 0

            chosen = st.selectbox(
                "Select a previously uploaded PDF",
                options=options,
                index=default_idx,
                format_func=lambda k: "— Choose a PDF from upload history —" if k == placeholder_key else labels[k],
                label_visibility="collapsed",
                key="pdf_history_selectbox",
            )
            if chosen != placeholder_key and chosen != st.session_state.pdf_hash:
                st.session_state.use_sample_pdf = False
                if _activate_cached_pdf(chosen):
                    st.rerun()

    with col_font:
        st.markdown(
            f'<div class="control-panel-label">Output Font Size '
            f'<span class="history-count-badge">{st.session_state.output_font_size}px</span></div>',
            unsafe_allow_html=True,
        )
        font_size = st.slider(
            "Output Font Size",
            min_value=12,
            max_value=24,
            value=int(st.session_state.output_font_size),
            step=1,
            label_visibility="collapsed",
            help="Slide left or right to decrease or increase the answer font size.",
        )
        if font_size != st.session_state.output_font_size:
            st.session_state.output_font_size = int(font_size)
            st.rerun()


def render_sidebar(cfg: Dict[str, Any], total_uploaded_pdfs: int) -> tuple[int, float]:
    """Render the sidebar control center and return retrieval settings."""
    embed_ready = _is_key_configured(
        cfg["api_key"], ("your_actual_api_key", "your_api_key_here", "your_gemini_api_key_here")
    )
    llm_ready = _is_key_configured(
        cfg["llm_api_key"], ("freellmapi-...", "freellmapi-your_key_here")
    )

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-icon">⚡</div>
                <div>
                    <div class="sidebar-brand-title">Control Center</div>
                    <div class="sidebar-brand-sub">Retrieval & Workspace</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Active Document summary
        st.markdown('<div class="sidebar-section-label">Active Document</div>', unsafe_allow_html=True)
        if st.session_state.faiss_index is not None:
            safe_name = html.escape(str(st.session_state.pdf_name or "Document.pdf"))
            cache_text = "Disk Cache" if st.session_state.is_cached_index else "Fresh Index"
            st.markdown(
                f"""
                <div class="status-card">
                    <div class="status-row"><span>File</span><strong title="{safe_name}">{safe_name[:22] + ("…" if len(safe_name) > 22 else "")}</strong></div>
                    <div class="status-row"><span>Pages</span><strong>{st.session_state.total_pages}</strong></div>
                    <div class="status-row"><span>Chunks</span><strong>{st.session_state.total_chunks}</strong></div>
                    <div class="status-row"><span>Vector Store</span><strong>{cache_text}</strong></div>
                    <div class="status-row"><span>Total PDFs Uploaded</span><strong>{total_uploaded_pdfs}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="status-card">
                    <div class="status-row"><span>Status</span><strong>Waiting for PDF</strong></div>
                    <div class="status-row"><span>Total PDFs Uploaded</span><strong>{total_uploaded_pdfs}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sidebar-section-label">Retrieval Precision</div>', unsafe_allow_html=True)
        top_k = st.slider(
            "Top-K Retrieved Chunks",
            min_value=1,
            max_value=8,
            value=min(max(cfg["top_k"], 1), 8),
            help=(
                "Number of best-matching starting chunks. Adjacent continuation chunks "
                "may also be included when a section spans pages."
            ),
        )
        min_similarity = st.slider(
            "Minimum Relevance Score",
            min_value=0.0,
            max_value=0.8,
            value=min(max(cfg["min_similarity"], 0.0), 0.8),
            step=0.02,
            help="Queries below this cosine similarity score stop before calling the LLM.",
        )

        st.markdown('<div class="sidebar-section-label">Session Actions</div>', unsafe_allow_html=True)
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            if st.session_state.pdf_hash:
                st.session_state.chat_histories_by_hash[st.session_state.pdf_hash] = []
            st.rerun()

        if st.session_state.chat_history:
            transcript = _build_markdown_transcript(
                st.session_state.pdf_name, st.session_state.chat_history
            )
            st.download_button(
                "Export Q&A (.md)",
                data=transcript,
                file_name="pdf_qa_transcript.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.markdown('<div class="sidebar-section-label">Engine Status</div>', unsafe_allow_html=True)
        embed_dot = "dot-ready" if embed_ready else "dot-warn"
        llm_dot = "dot-ready" if llm_ready else "dot-warn"
        embed_label = html.escape(cfg["embedding_model"])
        llm_label = html.escape(cfg["llm_model"])
        mode_label = "Dark" if st.session_state.theme_mode == "dark" else "Light"
        st.markdown(
            f"""
            <div class="status-card">
                <div class="status-row">
                    <span><span class="status-dot {embed_dot}"></span>Embeddings</span>
                    <strong>{embed_label if embed_ready else "Key missing"}</strong>
                </div>
                <div class="status-row">
                    <span><span class="status-dot {llm_dot}"></span>LLM</span>
                    <strong>{llm_label if llm_ready else "Key missing"}</strong>
                </div>
                <div class="status-row">
                    <span>Color Mode</span>
                    <strong>{mode_label} ({st.session_state.output_font_size}px)</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not embed_ready:
            st.warning(
                "No valid `GEMINI_API_KEY` found in `.env` (needed for embeddings)."
            )
        if not llm_ready:
            st.warning(
                "No valid `LLM_API_KEY` found in `.env` (needed for answer generation)."
            )

    return top_k, min_similarity


def render_onboarding_section() -> None:
    """Render a calm 3-step workflow and optional sample PDF quick-start."""
    st.markdown(
        """
        <div class="onboarding-grid">
            <div class="step-card">
                <div class="step-num">1</div>
                <div class="step-title">Upload Document</div>
                <div class="step-desc">Drop any text-based PDF (up to 1 GB). Pages are extracted with exact 1-based numbering.</div>
            </div>
            <div class="step-card">
                <div class="step-num">2</div>
                <div class="step-title">Semantic Indexing</div>
                <div class="step-desc">Chunks are embedded and cached locally in FAISS so repeat sessions open from the history dropdown.</div>
            </div>
            <div class="step-card">
                <div class="step-num">3</div>
                <div class="step-title">Ask, Listen & Verify</div>
                <div class="step-desc">Get cited answers with Read Aloud line-and-word highlighting, inspectable excerpts, and adjustable font size.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if SAMPLE_PDF_PATH.exists():
        col_info, col_btn = st.columns([3, 1.35], vertical_alignment="center")
        with col_info:
            st.caption("Want to explore the workspace immediately without picking a file?")
        with col_btn:
            if st.button("Load sample.pdf", type="primary", use_container_width=True):
                st.session_state.use_sample_pdf = True
                st.rerun()


def render_document_telemetry(is_sample: bool) -> None:
    """Render the active PDF status strip."""
    safe_name = html.escape(str(st.session_state.pdf_name or "Document.pdf"))
    badge_text = "Cached Ready" if st.session_state.is_cached_index else "Indexed Ready"
    qa_count = len(st.session_state.chat_history)

    st.markdown(
        f"""
        <div class="doc-telemetry">
            <div class="doc-name-wrap">
                <span class="doc-badge">● {badge_text}</span>
                <span class="doc-filename" title="{safe_name}">📄 {safe_name}</span>
            </div>
            <div class="doc-metrics">
                <span class="metric-chip">Pages: <strong>{st.session_state.total_pages}</strong></span>
                <span class="metric-chip">Chunks: <strong>{st.session_state.total_chunks}</strong></span>
                <span class="metric-chip">Questions: <strong>{qa_count}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_sample:
        _, unload_col = st.columns([4.5, 1.2])
        with unload_col:
            if st.button("Unload sample.pdf", use_container_width=True):
                st.session_state.use_sample_pdf = False
                st.session_state.selected_history_hash = None
                reset_pdf_state()
                st.rerun()


def render_suggested_prompts() -> None:
    """Render quick-start prompt chips when chat history is empty."""
    st.markdown('<div class="prompts-label">Suggested Starting Questions</div>', unsafe_allow_html=True)
    cols = st.columns(len(SUGGESTED_QUESTIONS))
    for idx, prompt_text in enumerate(SUGGESTED_QUESTIONS):
        with cols[idx]:
            if st.button(prompt_text, key=f"starter_q_{idx}", use_container_width=True):
                st.session_state.pending_question = prompt_text
                st.rerun()


def render_chat_history() -> None:
    """Display the user/AI conversation history with Read Aloud, citations, and excerpts."""
    history = st.session_state.chat_history
    last_idx = len(history) - 1

    for idx, entry in enumerate(history):
        with st.chat_message("user", avatar="👤"):
            st.markdown('<div class="role-label role-user">You</div>', unsafe_allow_html=True)
            st.write(entry["question"])

        with st.chat_message("assistant", avatar="📘"):
            st.markdown('<div class="role-label role-ai">PDF Intelligence</div>', unsafe_allow_html=True)
            st.write(entry["answer"])

            sources = entry.get("sources") or []
            is_refusal = entry["answer"].strip() == NOT_FOUND_MESSAGE

            if sources:
                pills_html = "".join(
                    f'<span class="citation-pill">Page {int(p)}</span>' for p in sources
                )
                st.markdown(
                    f'<div class="citations-wrap"><span class="citations-title">📚 Sources</span>{pills_html}</div>',
                    unsafe_allow_html=True,
                )
            elif is_refusal:
                st.markdown(
                    '<div class="citations-wrap"><span class="guard-pill">🛡️ Hallucination Guard · Not stated in PDF</span></div>',
                    unsafe_allow_html=True,
                )

            with st.expander(
                "🔊 Read Aloud (Live Line & Word Highlight)",
                expanded=(idx == last_idx),
            ):
                render_read_aloud_player(
                    answer_text=entry["answer"],
                    msg_idx=idx,
                    theme_mode=st.session_state.theme_mode,
                    output_font_size=st.session_state.output_font_size,
                )

            retrieved_chunks = entry.get("retrieved_chunks") or []
            if retrieved_chunks:
                with st.expander(f"Inspect {len(retrieved_chunks)} matched PDF excerpt(s)", expanded=False):
                    for c_idx, chunk in enumerate(retrieved_chunks, start=1):
                        score_pct = int(round(float(chunk.get("score", 0.0)) * 100))
                        page_num = int(chunk.get("page", 0))
                        preview = html.escape(str(chunk.get("text", "")).strip())
                        st.markdown(
                            f"""
                            <div class="excerpt-card">
                                <div class="excerpt-meta">
                                    <span>Excerpt {c_idx} · Page {page_num}</span>
                                    <span>Relevance: {score_pct}%</span>
                                </div>
                                <div class="excerpt-body">{preview}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


def _submit_question(question: str, top_k: int, min_similarity: float) -> None:
    """Run grounded retrieval + LLM generation for a submitted question."""
    clean_q = (question or "").strip()
    if not clean_q:
        st.warning("Please enter a question.")
        return

    if st.session_state.faiss_index is None:
        st.warning("Please upload a PDF first.")
        return

    try:
        with st.spinner("Searching PDF and generating grounded answer..."):
            result = answer_question(
                question=clean_q,
                index=st.session_state.faiss_index,
                chunks=st.session_state.chunks,
                top_k=top_k,
                min_similarity=min_similarity,
            )
        st.session_state.chat_history.append(
            {
                "question": clean_q,
                "answer": result["answer"],
                "sources": result["sources"],
                "retrieved_chunks": result.get("retrieved_chunks") or [],
            }
        )
        _save_active_chat_for_hash()
        st.rerun()
    except ValueError as exc:
        st.warning(str(exc))
    except RuntimeError as exc:
        st.error(str(exc))
    except Exception:
        st.error("An unexpected error occurred while answering your question.")


def main() -> None:
    init_session_state()
    inject_custom_styles(
        theme_mode=st.session_state.theme_mode,
        output_font_size=st.session_state.output_font_size,
    )
    cfg = get_config()
    pdf_history = get_uploaded_pdf_history()

    top_k, min_similarity = render_sidebar(cfg, total_uploaded_pdfs=len(pdf_history))
    render_hero_header()
    render_workspace_controls(pdf_history)

    # PDF Upload
    uploaded_file = st.file_uploader(
        "Upload your PDF document",
        type=["pdf"],
        help="Upload a PDF document (up to 1 GB / 1024 MB).",
    )

    using_sample = False
    if uploaded_file is not None:
        uploader_key = f"{uploaded_file.name}:{uploaded_file.size}"
        # Only re-activate from uploader when the uploaded file actually changes
        # so selecting an older PDF from the History dropdown stays active.
        if uploader_key != st.session_state.last_uploader_key:
            st.session_state.last_uploader_key = uploader_key
            st.session_state.use_sample_pdf = False
            if not uploaded_file.name.lower().endswith(".pdf"):
                st.session_state.selected_history_hash = None
                reset_pdf_state()
                st.error("Please upload a valid PDF file.")
            else:
                try:
                    pdf_bytes = uploaded_file.getvalue()
                    process_uploaded_pdf(pdf_bytes, uploaded_file.name)
                    pdf_history = get_uploaded_pdf_history()
                except (ValueError, RuntimeError) as exc:
                    st.session_state.selected_history_hash = None
                    reset_pdf_state()
                    st.error(str(exc))
                except Exception:
                    st.session_state.selected_history_hash = None
                    reset_pdf_state()
                    st.error("Failed to process the uploaded PDF. Please try another file.")
    else:
        if st.session_state.last_uploader_key is not None:
            # User explicitly cleared the uploaded file widget
            st.session_state.last_uploader_key = None
            if st.session_state.selected_history_hash == st.session_state.pdf_hash:
                st.session_state.selected_history_hash = None
                reset_pdf_state()

    if st.session_state.use_sample_pdf and SAMPLE_PDF_PATH.exists():
        using_sample = True
        try:
            process_uploaded_pdf(SAMPLE_PDF_PATH.read_bytes(), SAMPLE_PDF_PATH.name)
            pdf_history = get_uploaded_pdf_history()
        except (ValueError, RuntimeError) as exc:
            st.session_state.use_sample_pdf = False
            st.session_state.selected_history_hash = None
            reset_pdf_state()
            st.error(str(exc))
        except Exception:
            st.session_state.use_sample_pdf = False
            st.session_state.selected_history_hash = None
            reset_pdf_state()
            st.error("Failed to load sample.pdf.")
    elif st.session_state.selected_history_hash and st.session_state.faiss_index is None:
        _activate_cached_pdf(st.session_state.selected_history_hash)

    # Main document area
    if st.session_state.faiss_index is not None:
        render_document_telemetry(is_sample=using_sample)
        if not st.session_state.chat_history:
            render_suggested_prompts()
    else:
        render_onboarding_section()

    # Render existing chat messages
    if st.session_state.chat_history:
        render_chat_history()

    # Process clicked starter question if queued
    pending = st.session_state.pending_question
    if pending is not None:
        st.session_state.pending_question = None
        _submit_question(pending, top_k=top_k, min_similarity=min_similarity)

    # Question input
    question = st.chat_input(
        "Ask a question about your PDF..."
        if st.session_state.faiss_index is not None
        else "Upload a PDF above to start asking questions...",
        disabled=st.session_state.faiss_index is None,
    )
    if question is not None:
        _submit_question(question, top_k=top_k, min_similarity=min_similarity)


if __name__ == "__main__":
    main()
