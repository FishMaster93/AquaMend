"""Paths used by all scripts. Override with environment variables:
  AQUAMEND_FEATURES  pre-extracted, aligned audio-visual features (see README, "Data format")
  AQUAMEND_RESULTS   directory for result files (created if missing)
  AQUAMEND_FIGS      directory for figures (created if missing)
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.environ.get('AQUAMEND_FEATURES', os.path.join(ROOT, 'data', 'features.pt'))
RESULTS = os.environ.get('AQUAMEND_RESULTS', os.path.join(ROOT, 'results'))
FIGS = os.environ.get('AQUAMEND_FIGS', os.path.join(ROOT, 'figs'))
BLANK = os.path.join(ROOT, 'assets', 'blank_features.pt')
SESSIONS = os.path.join(ROOT, 'data', 'train_sessions.pt')
os.makedirs(RESULTS, exist_ok=True)
