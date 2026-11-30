"""Standalone entrypoint for Project 3: Student Performance Prediction."""

import streamlit as st
from ui import render_app

st.set_page_config(page_title="ML Student Performance", page_icon="🤖", layout="wide")
render_app()
