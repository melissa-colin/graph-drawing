"""Énergie et CO2 d'un bloc de calcul, mesurés par codecarbon (hors ligne, réseau français, notre processus seul).

    from carbon import track
    with track("entrainement"):
        ...

Chaque bloc ajoute une ligne à runs/emissions.csv. Sur un serveur à plusieurs GPU, fixer CUDA_VISIBLE_DEVICES.
"""
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def track(name, out="runs/emissions.csv"):
    from codecarbon import OfflineEmissionsTracker
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tracker = OfflineEmissionsTracker(country_iso_code="FRA", project_name=name, output_dir=str(out.parent),
                                      output_file=out.name, tracking_mode="process", log_level="error")
    tracker.start()
    try:
        yield tracker
    finally:
        tracker.stop()
