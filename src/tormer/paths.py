"""Where TORmer keeps the files it generates: the folder out/ of the project (two levels above this file)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'out')
