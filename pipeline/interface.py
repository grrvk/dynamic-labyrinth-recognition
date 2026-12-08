"""Streamlit app: board photo -> checked reconstruction -> DYNLAB file.

    streamlit run pipeline/interface.py

The pages live in pipeline/wizard/ (app.py: layout and steps).
"""

from wizard.app import run

run()
