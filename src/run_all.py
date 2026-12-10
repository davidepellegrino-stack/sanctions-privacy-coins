"""Reproduce every table and figure in one command.

    python src/run_all.py            # download prices, then run every step
    python src/run_all.py --no-fetch # reuse the CSVs already in data/

Steps run in the order below; the first failure stops the run and names the step.
"""
import argparse
import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_FOLDER, EVENTS_FILE, OUTPUT_FOLDER  # noqa: E402

# (module, label). Every module exposes main(data_folder, events_file, output_folder),
# except the descriptive tables, which do not use the events file.
STEPS = [
    ("descriptive_stats", "Table 5.1 full-sample statistics"),
    ("descriptive_stats_split", "Table 5.2 pre/post delisting statistics"),
    ("event_study", "Event study: market model and CARs"),
    ("bmp_corrado_tests", "BMP and Corrado tests"),
    ("caar", "CAAR paths with 95% bands"),
    ("did_regression", "Difference-in-differences on volumes"),
    ("robustness", "Robustness checks"),
]
NO_EVENTS = {"descriptive_stats", "descriptive_stats_split"}


def run_step(module_name, data_folder, events_file, output_folder):
    module = importlib.import_module(module_name)
    if module_name in NO_EVENTS:
        return module.main(data_folder, output_folder)
    return module.main(data_folder, events_file, output_folder)


def main(data_folder=DATA_FOLDER, events_file=EVENTS_FILE, output_folder=OUTPUT_FOLDER,
         fetch=True):
    if fetch:
        print("=== Fetch prices from Yahoo Finance ===")
        importlib.import_module("fetch_data").fetch_all(folder=data_folder)
    for name, label in STEPS:
        print(f"\n=== {label} ({name}.py) ===")
        start = time.time()
        try:
            run_step(name, data_folder, events_file, output_folder)
        except Exception as err:
            raise RuntimeError(f"step '{name}' failed: {err}") from err
        print(f"--- done in {time.time() - start:.1f} s")
    print(f"\nAll {len(STEPS)} steps finished; tables are in {output_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-fetch", action="store_true",
                        help="skip the download and reuse the price CSVs in data/")
    main(fetch=not parser.parse_args().no_fetch)
