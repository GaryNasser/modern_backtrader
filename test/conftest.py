import pytest
import pandas as pd
import numpy as np

SAMPLE_START = '2015-01-01'
PERIODS = 1000

@pytest.fixture
def sample_data():
    dates = pd.date_range(SAMPLE_START, periods=PERIODS, freq='D')
    df = pd.DataFrame({
        'open': np.random.randn(PERIODS) + 100,
        'high': np.random.randn(PERIODS) + 102,
        'low': np.random.randn(PERIODS) + 98,
        'close': np.random.randn(PERIODS) + 100,
        'volume': np.random.randint(1000, 10000, PERIODS)
    }, index=dates)

    return df