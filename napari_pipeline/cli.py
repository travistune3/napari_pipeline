import runpy
from pathlib import Path


def main():
    pipeline_path = Path(__file__).parent.parent / 'pipeline.py'
    runpy.run_path(str(pipeline_path), run_name='__main__')
