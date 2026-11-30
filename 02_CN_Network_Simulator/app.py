"""Standalone entrypoint for Project 2: Department Network Design and Simulation."""

import streamlit as st
from ui import render_app

st.set_page_config(page_title="CN Network Simulator", page_icon="🌐", layout="wide")
render_app()
