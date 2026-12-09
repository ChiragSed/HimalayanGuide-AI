"""Apply the app's shared visual language without changing widget behavior."""

from pathlib import Path

import streamlit as st

from app.components.images import image_uri

CSS_PATH = Path(__file__).resolve().parents[2] / "assets" / "css" / "app.css"


def apply_styles() -> None:
    css = CSS_PATH.read_text(encoding="utf-8")
    css = css.replace("__HERO_IMAGE__", image_uri("annapurna"))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
