from pathlib import Path
import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    path = Path(file_path)
    df = pd.read_csv(path, parse_dates=['Date'])
    return df
