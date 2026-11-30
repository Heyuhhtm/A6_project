"""Standalone entrypoint for Project 1: DAA Algorithm Visualizer."""

import streamlit as st
from ui import render_app

st.set_page_config(page_title="DAA Algorithm Visualizer", page_icon="📊", layout="wide")
render_app()
