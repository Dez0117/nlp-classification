from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List, Optional, Any, Union
import pandas as pd
import numpy as np
from collections import Counter
from nlp import compute_ngram_metrics

class NgramFeatureSelector(BaseEstimator, TransformerMixin):
    """Select and keep only top-k tokens in each token list."""

    def __init__(self, top_k: int = 100):
        self.top_k: int = top_k
        self.selected_tokens_: Optional[List[str]] = None

    def fit(self, X: Any, y: Optional[Any] = None):
        # X is an iterable of token lists
        if y is not None:
            ngram_metrics = compute_ngram_metrics(
                texts_tokenized=X,
                labels=y,
                n=3,
                metric='anova_f',
                min_count=50
            )
            self.selected_tokens_ = list(ngram_metrics.keys())[:self.top_k]
        else:
            from collections import Counter
            all_tokens = [token for tokens in X if tokens for token in tokens]
            token_counts = Counter(all_tokens)
            self.selected_tokens_ = [token for token, _ in token_counts.most_common(self.top_k)]

        return self

    def transform(self, X: Any):
        if self.selected_tokens_ is None:
            return X
        selected = set(self.selected_tokens_)
        # Keep original structure: list of tokens per sample
        return [[token for token in (tokens or []) if token in selected] for tokens in X]


class TokenFrequencyFilter(BaseEstimator, TransformerMixin):
    """Filter tokens that appear less than min_frequency times across all samples.
    
    This transformer removes tokens that don't meet the minimum frequency threshold
    from tokenized text data. It can work with both DataFrame columns and lists of token lists.
    """

    def __init__(self, min_frequency: int = 50, columns: Optional[List[str]] = None):
        """Initialize the TokenFrequencyFilter.
        
        Args:
            min_frequency: Minimum frequency threshold for keeping tokens
            columns: List of column names to process (for DataFrame input). 
                    If None, processes all columns containing lists.
        """
        self.min_frequency: int = min_frequency
        self.columns: Optional[List[str]] = columns
        self.frequent_tokens_: Optional[set] = None

    def fit(self, X: Union[pd.DataFrame, List[List[str]]], y: Optional[Any] = None) -> 'TokenFrequencyFilter':
        """Fit the transformer by computing token frequencies.
        
        Args:
            X: DataFrame with tokenized text columns or list of token lists
            y: Target values (ignored)
            
        Returns:
            self
        """
        all_tokens = []
        
        if isinstance(X, pd.DataFrame):
            # Handle DataFrame input
            if self.columns is None:
                # Auto-detect columns containing lists
                columns_to_process = []
                for col in X.columns:
                    if not X[col].empty and isinstance(X[col].iloc[0], list):
                        columns_to_process.append(col)
            else:
                columns_to_process = [col for col in self.columns if col in X.columns]
            
            # Flatten all tokens from specified columns
            for col in columns_to_process:
                column_tokens = [token for token_list in X[col] for token in token_list]
                all_tokens.extend(column_tokens)
        else:
            # Handle list of token lists input
            for token_list in X:
                if token_list:  # Skip empty lists
                    all_tokens.extend(token_list)
        
        # Count token frequencies
        token_counts = Counter(all_tokens)
        
        # Get tokens that meet the minimum frequency threshold
        self.frequent_tokens_ = {
            token for token, count in token_counts.items() 
            if count >= self.min_frequency
        }
        
        return self

    def transform(self, X: Union[pd.DataFrame, List[List[str]]]) -> Union[pd.DataFrame, List[List[str]]]:
        """Filter tokens based on frequency threshold.
        
        Args:
            X: DataFrame with tokenized text columns or list of token lists
            
        Returns:
            DataFrame or list with filtered tokens
        """
        if self.frequent_tokens_ is None:
            raise ValueError("Transformer must be fitted before transform")
        
        if isinstance(X, pd.DataFrame):
            # Handle DataFrame input
            df_filtered = X.copy()
            
            if self.columns is None:
                # Auto-detect columns containing lists
                columns_to_process = []
                for col in X.columns:
                    if not X[col].empty and isinstance(X[col].iloc[0], list):
                        columns_to_process.append(col)
            else:
                columns_to_process = [col for col in self.columns if col in X.columns]
            
            # Filter tokens in each column
            for col in columns_to_process:
                df_filtered[col] = df_filtered[col].apply(
                    lambda token_list: [token for token in token_list if token in self.frequent_tokens_]
                )
            
            return df_filtered
        else:
            # Handle list of token lists input
            return [
                [token for token in token_list if token in self.frequent_tokens_] 
                for token_list in X
            ]

    def get_frequent_tokens(self) -> set:
        """Get the set of frequent tokens after fitting.
        
        Returns:
            Set of tokens that meet the frequency threshold
        """
        if self.frequent_tokens_ is None:
            raise ValueError("Transformer must be fitted before getting frequent tokens")
        return self.frequent_tokens_.copy()