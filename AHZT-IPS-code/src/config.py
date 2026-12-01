"""The main Paths.   Set the environment variable AHZT_ROOT to move data/results elsewhere; default is the package folder."""



import os
ROOT = os.environ.get('AHZT_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
DATA = os.path.join(ROOT, 'data') + '/'
CACHE = os.path.join(ROOT, 'cache') + '/'
RESULTS = os.path.join(ROOT, 'results') + '/'
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
