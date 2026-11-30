"""Standalone entrypoint for Project 4: AI-Powered Student Assistance System."""

import streamlit as st
from ui import render_app

st.set_page_config(page_title="AI Student Assistant", page_icon="💬", layout="wide")
render_app()
