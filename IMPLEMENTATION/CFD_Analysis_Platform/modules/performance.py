
def evaluate_dataset(df):

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }
