"""Page setup, the step rail in the sidebar, and dispatch to the pages."""

import streamlit as st

from wizard import session, steps

PAGES = {1: steps.upload, 2: steps.rotations, 3: steps.switch_states, 4: steps.export}

# "Moss and chestnut": pale sage page, a slim chestnut rail with round step
# markers, Young Serif titles over Figtree. Styling hooks are keyed
# containers (class st-key-<key>), so it does not depend on Streamlit's
# internal class names.
CSS = """
<style>
.stApp {background: #E6E8DD;}
.block-container {padding-top: 2rem; max-width: 1420px;}
[data-testid="stImage"] img {border-radius: 14px;}

/* step rail */
[data-testid="stSidebar"] {width: 128px !important; min-width: 128px !important;}
[data-testid="stSidebarContent"] {padding: 1.2rem 0.4rem;}
.rail-logo {font-family: "Young Serif", serif; font-size: 1.7rem; color: #F6D9A8;
  text-align: center; margin-bottom: 1.1rem;}
[class*="st-key-rail-"] {align-items: center; gap: 0.25rem; margin-bottom: 0.9rem;}
[class*="st-key-rail-"] .stButton button {width: 2.8rem; height: 2.8rem; min-height: 0;
  padding: 0; border-radius: 50%; border: 2px solid #8A5A44; background: transparent;
  color: #F1E6DA; font-weight: 700;}
[class*="st-key-rail-done"] .stButton button {background: #8A5A44;}
[class*="st-key-rail-now"] .stButton button {background: #6E7F3E; border-color: #A9B86E; color: #fff;}
.rail-label {font-size: 0.74rem; line-height: 1.2; text-align: center; color: #D7C2AE;}
[class*="st-key-rail-now"] .rail-label {color: #FFFFFF; font-weight: 600;}

/* page */
.page-title {font-family: "Young Serif", serif; font-size: 2.4rem; line-height: 1.1;
  margin: 0 0 0.35rem; color: #2C2A22;}
.page-lead {color: #686757; margin: 0 0 1.4rem; max-width: 64ch; font-size: 1.03rem;}
.pill {display: inline-block; background: #DDE3C8; color: #3F4A1F; border-radius: 999px;
  padding: 0.4rem 0.95rem; font-weight: 600; white-space: nowrap; float: right;}
.piece-title {font-family: "Young Serif", serif; font-size: 1.45rem; margin: 0;}
.piece-meta {color: #686757; margin: 0 0 0.7rem;}
.tray-title {font-weight: 700; margin: 0 0 0.6rem;}

[class*="st-key-card-"] {background: #F7F7F1; border: 1px solid #D2D4C3; border-radius: 18px;
  padding: 1.2rem 1.3rem 1.3rem;}
[class*="st-key-option-"] {background: #FFFFFF; border: 1px solid #D2D4C3; border-radius: 12px;
  padding: 0.35rem; gap: 0.3rem;}
[class*="st-key-option-current"] {border: 2px solid #6E7F3E; background: #F1F4E4;}

.stButton button, .stDownloadButton button {border-radius: 999px;}
[class*="st-key-continue_"] .stButton button {background: #5B3423; border-color: #5B3423;
  color: #FFFFFF; padding: 0.55rem 1.4rem; font-weight: 700;}

.legend {display: flex; flex-wrap: wrap; gap: 0.35rem 1.1rem; color: #686757;
  font-size: 0.88rem; margin-top: 0.5rem;}
.legend span {display: inline-flex; align-items: center; gap: 0.4rem;}
.legend i {display: inline-block;}
.legend .dot {width: 11px; height: 11px; border-radius: 50%;}
.legend .box {width: 14px; height: 14px; border-radius: 4px; border: 3px solid;}
</style>
"""


def sidebar(step):
    with st.sidebar:
        st.markdown('<div class="rail-logo">D</div>', unsafe_allow_html=True)
        has_detection = session.detection() is not None
        visible = session.visible_steps()
        for i, s in enumerate(visible, start=1):
            done = has_detection and visible.index(s) < visible.index(step)
            state = "now" if s == step else "done" if done else "todo"
            with st.container(key=f"rail-{state}-{s}"):
                st.button("✓" if done else str(i), key=f"nav_{s}",
                          disabled=not has_detection and s != 1,
                          on_click=session.go, args=(s,), help=session.STEPS[s])
                st.markdown(f'<div class="rail-label">{session.STEPS[s]}</div>',
                            unsafe_allow_html=True)


def run():
    st.set_page_config(page_title="Board to DYNLAB", page_icon=":material/grid_on:",
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    step = session.current_step()
    sidebar(step)
    PAGES[step]()
