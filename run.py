"""python run.py: her şeyi baştan çalıştırır ve raporu üretir."""

from src.project import ROOT, run_project
from src.reporting import build_report


def main():
    result = run_project()
    path = build_report(ROOT, result)
    print(f'PDF hazır: {path}', flush=True)


if __name__ == '__main__':
    main()
