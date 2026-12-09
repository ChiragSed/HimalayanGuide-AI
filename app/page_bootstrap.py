"""Give direct page links the same app frame as navigation from Home."""

from pathlib import Path
import runpy

import streamlit as st

FRAME_KEY = "_himalayan_frame_active"


def render_frame_if_needed() -> bool:
    # On the first request after server startup, Streamlit 1.51 may select a
    # file from pages/ before the entry point has registered st.navigation.
    # Re-enter the public entry point once; the frame flag prevents recursion.
    if st.session_state.get(FRAME_KEY):
        return False
    runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
    return True
