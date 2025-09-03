import pandas as pd
from io import StringIO

def get_correlation_matrix(df, target_column):
    """
    Calculates and returns the correlation of all numeric columns with a single target column.
    This function is best used for single-target regression or classification problems.
    """
    # This function expects target_column to be a list, but it only works with the first element.
    if isinstance(target_column, list):
        if len(target_column) > 1:
            return "Correlation matrix helper only supports a single target column."
        target_column = target_column[0]
        
    try:
        df_numeric = df.apply(pd.to_numeric, errors='coerce')
        df_numeric = df_numeric.dropna(axis=1, how='all')
        
        if target_column not in df_numeric.columns:
            return f"Target column '{target_column}' is not numeric or could not be converted."
            
        correlation = df_numeric.corr()[[target_column]].sort_values(by=target_column, ascending=False)
        return correlation.to_string()
    except Exception as e:
        return f"Error calculating correlation: {e}"

def get_data_summary(df):
    """
    Returns a string containing df.info() and df.describe() for a general overview.
    This is a good first step for any analysis.
    """
    buffer = StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    describe_str = df.describe(include='all').to_string()
    return f"--- Data Info ---\n{info_str}\n\n--- Data Description ---\n{describe_str}"

def get_missing_values(df):
    """
    Returns a count of missing values for each column that has them.
    Essential for deciding on an imputation strategy.
    """
    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]
    if missing_values.empty:
        return "No missing values found in the dataset."
    return missing_values.to_string()
