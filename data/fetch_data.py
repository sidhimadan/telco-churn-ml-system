
from pathlib import Path

import pandas as pd


# IBM Telco Customer Churn dataset URL
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/watsonx-ai-samples/"
    "master/cpd4.5/data/customer_churn/"
    "WA_FnUseC_TelcoCustomerChurn.csv"
)

# Define the local dataset path
DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "telco_churn.csv"


def fetch_data():
    """Download and save the IBM Telco Customer Churn dataset."""

    print("Downloading IBM Telco Customer Churn dataset...")

    try:
        df = pd.read_csv(DATA_URL)

        # Basic dataset validation
        if df.empty:
            raise ValueError("Downloaded dataset is empty.")

        if not {"customerID", "Churn"}.issubset(df.columns):
            raise ValueError("Required columns are missing.")

        # Save the original dataset locally
        df.to_csv(DATA_PATH, index=False)

        print("Dataset downloaded successfully.")
        print(f"Saved to: {DATA_PATH}")
        print(f"Number of rows: {df.shape[0]}")
        print(f"Number of columns: {df.shape[1]}")

        return df

    except Exception as error:
        print(f"Dataset download failed: {error}")
        raise


if __name__ == "__main__":
    fetch_data()
