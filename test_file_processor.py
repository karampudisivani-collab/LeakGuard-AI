import streamlit as st
from file_processor import render_file_processor

st.set_page_config(page_title="LeakGuard AI — File Processing Test", layout="wide")
render_file_processor()
