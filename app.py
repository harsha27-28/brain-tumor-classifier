import io
import os
import random
import re
import time
import zipfile
from datetime import datetime, timedelta, timezone
import base64
import hashlib
import hmac
import secrets
import sqlite3
from urllib.parse import quote

import joblib
import numpy as np
import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="MRI NeuroScan AI", page_icon="🧠", layout="centered")

LABELS = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "notumor": "No Tumor Detected",
    "pituitary": "Pituitary Tumor",
}

# ---------------------------------------------------------------
# Background (medical / tumor theme)
# Put a file named background.jpg next to app.py to use your own image.
# ---------------------------------------------------------------
BRAIN_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 800' preserveAspectRatio='xMidYMid slice'>
  <defs>
    <radialGradient id='t' cx='50%' cy='50%' r='50%'>
      <stop offset='0%' stop-color='#ff5a4d' stop-opacity='0.95'/>
      <stop offset='60%' stop-color='#ff5a4d' stop-opacity='0.25'/>
      <stop offset='100%' stop-color='#ff5a4d' stop-opacity='0'/>
    </radialGradient>
    <radialGradient id='g' cx='50%' cy='45%' r='60%'>
      <stop offset='0%' stop-color='#1b6ca8' stop-opacity='0.55'/>
      <stop offset='100%' stop-color='#0a1a33' stop-opacity='0'/>
    </radialGradient>
  </defs>
  <rect width='1200' height='800' fill='#07152b'/>
  <ellipse cx='600' cy='380' rx='520' ry='360' fill='url(#g)'/>
  <g fill='none' stroke='#5fd4ff' stroke-opacity='0.45' stroke-width='3' stroke-linecap='round'>
    <path d='M600 150 C480 120 340 170 320 290 C270 310 250 400 300 450 C290 520 360 580 440 570 C480 620 560 640 620 610 C700 650 790 620 830 560 C920 560 980 480 940 410 C990 350 950 260 880 240 C860 160 720 110 600 150 Z'/>
    <path d='M600 150 C590 260 610 330 600 420 C590 500 610 560 620 610'/>
    <path d='M380 250 C430 230 470 270 450 310 C430 350 380 330 400 380'/>
    <path d='M470 200 C520 220 540 260 510 300 C480 340 520 380 560 360'/>
    <path d='M360 430 C410 410 450 450 430 490 C410 530 460 540 500 520'/>
    <path d='M700 190 C740 210 760 250 730 290 C700 330 740 360 780 340'/>
    <path d='M840 280 C880 300 890 350 860 380 C830 410 870 440 910 430'/>
    <path d='M690 470 C730 450 780 480 760 520 C740 560 790 570 820 540'/>
    <path d='M540 440 C580 470 560 520 520 540 C490 555 500 590 540 590'/>
  </g>
  <circle cx='770' cy='335' r='95' fill='url(#t)'/>
  <circle cx='770' cy='335' r='34' fill='#ff6b5e' fill-opacity='0.85'/>
  <circle cx='770' cy='335' r='62' fill='none' stroke='#ffb3ab' stroke-width='2.5' stroke-dasharray='7 7'/>
  <g stroke='#7fe3ff' stroke-opacity='0.35' stroke-width='6' stroke-linecap='round'>
    <path d='M90 120h36M108 102v36'/><path d='M1040 90h36M1058 72v36'/>
    <path d='M170 640h36M188 622v36'/><path d='M1010 690h36M1028 672v36'/>
    <path d='M1120 420h28M1134 406v28'/><path d='M60 380h28M74 366v28'/>
  </g>
  <polyline fill='none' stroke='#37e6a6' stroke-opacity='0.5' stroke-width='3'
    points='0,740 180,740 220,740 250,690 285,775 320,715 350,740 560,740 600,740 630,700 660,770 690,725 715,740 1200,740'/>
  <g fill='#7fe3ff' fill-opacity='0.5'>
    <circle cx='200' cy='250' r='4'/><circle cx='260' cy='210' r='3'/><circle cx='1000' cy='180' r='4'/>
    <circle cx='1060' cy='250' r='3'/><circle cx='980' cy='620' r='4'/><circle cx='230' cy='560' r='3'/>
  </g>
</svg>
"""


def set_background():
    if os.path.exists("background.jpg"):
        with open("background.jpg", "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        bg = f'url("data:image/jpeg;base64,{b64}")'
    else:
        bg = f'url("data:image/svg+xml;utf8,{quote(BRAIN_SVG)}")'

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(5,14,30,0.55), rgba(5,14,30,0.80)), {bg};
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        header[data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{
