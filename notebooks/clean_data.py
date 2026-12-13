"""Build ``data/reference_profiles.csv`` from the raw dataset.

The app's portfolio view needs the loan-to-income values of the deduplicated
historical applicants (a single ``loan_percent_income`` column, no pricing
columns and no outcome). Run from the project root:

    python notebooks/clean_data.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.data_prep import clean_data, load_raw_data, write_reference_profiles  # noqa: E402


def main() -> None:
    raw = load_raw_data()
    initial_rows = len(raw)

    clean_df = clean_data(raw)
    write_reference_profiles(clean_df)

    print(f"Rows before cleaning: {initial_rows}")
    print(f"Rows after cleaning: {len(clean_df)}")
    print(f"Removed rows: {initial_rows - len(clean_df)}")
    print(f"Saved reference profiles to: {config.REFERENCE_DATASET_PATH}")
    print("Missing values in final data:")
    print(clean_df.isnull().sum())


if __name__ == "__main__":
    main()
