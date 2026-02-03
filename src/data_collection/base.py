"""
Base Data Collector Classes

Provides abstract base classes and common functionality for all data collectors.
"""

import os
import logging
from abc import ABC, abstractmethod
from datetime import datetime, date, timedelta
from enum import Enum
from typing import Optional, Dict, List, Any, Union
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataProvider(Enum):
    """Supported data providers."""
    POLYGON = "polygon"
    TRADIER = "tradier"
    YAHOO = "yahoo"
    ALPHA_VANTAGE = "alpha_vantage"
    CBOE = "cboe"
    FRED = "fred"
    LOCAL = "local"


class TimeFrame(Enum):
    """Supported timeframes for OHLCV data."""
    MINUTE_1 = "1min"
    MINUTE_5 = "5min"
    MINUTE_15 = "15min"
    MINUTE_30 = "30min"
    HOUR_1 = "1hour"
    HOUR_4 = "4hour"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


@dataclass
class DataConfig:
    """Configuration for data collection."""
    provider: DataProvider
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    rate_limit: int = 5  # requests per second
    timeout: int = 30  # seconds
    retry_attempts: int = 3
    retry_delay: float = 1.0  # seconds
    cache_enabled: bool = True
    cache_dir: str = "data/cache"


@dataclass
class OptionsChainData:
    """Standardized options chain data structure."""
    symbol: str
    timestamp: datetime
    expiration: date
    strike: float
    option_type: str  # 'C' or 'P'
    bid: float
    ask: float
    last: float
    volume: int
    open_interest: int
    implied_volatility: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    rho: Optional[float] = None
    underlying_price: Optional[float] = None
    
    def mid_price(self) -> float:
        """Calculate mid price from bid/ask."""
        return (self.bid + self.ask) / 2
    
    def spread(self) -> float:
        """Calculate bid-ask spread."""
        return self.ask - self.bid
    
    def spread_pct(self) -> float:
        """Calculate spread as percentage of mid price."""
        mid = self.mid_price()
        return (self.spread() / mid * 100) if mid > 0 else 0.0


@dataclass
class OHLCVData:
    """Standardized OHLCV data structure."""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    timeframe: TimeFrame = TimeFrame.DAILY
    vwap: Optional[float] = None
    trades: Optional[int] = None
    
    def typical_price(self) -> float:
        """Calculate typical price (HLC average)."""
        return (self.high + self.low + self.close) / 3
    
    def range(self) -> float:
        """Calculate price range."""
        return self.high - self.low
    
    def body(self) -> float:
        """Calculate candle body size."""
        return abs(self.close - self.open)
    
    def is_bullish(self) -> bool:
        """Check if candle is bullish."""
        return self.close >= self.open


@dataclass
class IVSurfaceData:
    """Implied volatility surface data structure."""
    symbol: str
    timestamp: datetime
    strikes: np.ndarray  # Array of strikes
    expirations: np.ndarray  # Array of days to expiry
    iv_matrix: np.ndarray  # 2D matrix: rows=strikes, cols=expirations
    atm_iv: float
    
    def get_iv(self, strike: float, days_to_expiry: int) -> float:
        """Interpolate IV for specific strike and expiry."""
        from scipy.interpolate import RectBivariateSpline
        
        interp = RectBivariateSpline(
            self.strikes, self.expirations, self.iv_matrix
        )
        return float(interp(strike, days_to_expiry)[0, 0])
    
    def skew_25d(self, days_to_expiry: int) -> float:
        """Calculate 25-delta skew for given expiry."""
        # This is a placeholder - actual implementation would need delta mapping
        pass


class DataCollector(ABC):
    """Abstract base class for all data collectors."""
    
    def __init__(self, config: DataConfig):
        """
        Initialize data collector.
        
        Args:
            config: DataConfig object with provider settings
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._session = None
        self._rate_limiter = None
        
        # Setup cache directory
        if config.cache_enabled:
            self.cache_dir = Path(config.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    def fetch(
        self,
        symbol: str,
        start_date: Union[str, date, datetime],
        end_date: Union[str, date, datetime],
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch data for a symbol within date range.
        
        Args:
            symbol: Ticker symbol
            start_date: Start date for data
            end_date: End date for data
            **kwargs: Additional provider-specific parameters
        
        Returns:
            DataFrame with standardized columns
        """
        pass
    
    @abstractmethod
    def fetch_latest(self, symbol: str, **kwargs) -> pd.DataFrame:
        """
        Fetch latest/real-time data for a symbol.
        
        Args:
            symbol: Ticker symbol
            **kwargs: Additional parameters
        
        Returns:
            DataFrame with latest data
        """
        pass
    
    def _parse_date(self, date_input: Union[str, date, datetime]) -> date:
        """Convert various date formats to date object."""
        if isinstance(date_input, datetime):
            return date_input.date()
        elif isinstance(date_input, date):
            return date_input
        elif isinstance(date_input, str):
            for fmt in ['%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y', '%d-%m-%Y']:
                try:
                    return datetime.strptime(date_input, fmt).date()
                except ValueError:
                    continue
            raise ValueError(f"Could not parse date: {date_input}")
        else:
            raise TypeError(f"Unsupported date type: {type(date_input)}")
    
    def _get_cache_path(
        self, 
        symbol: str, 
        data_type: str,
        start_date: date,
        end_date: date
    ) -> Path:
        """Generate cache file path."""
        filename = f"{symbol}_{data_type}_{start_date}_{end_date}.parquet"
        return self.cache_dir / filename
    
    def _load_from_cache(self, cache_path: Path) -> Optional[pd.DataFrame]:
        """Load data from cache if exists and valid."""
        if not self.config.cache_enabled:
            return None
        
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                self.logger.debug(f"Loaded from cache: {cache_path}")
                return df
            except Exception as e:
                self.logger.warning(f"Cache read error: {e}")
                return None
        return None
    
    def _save_to_cache(self, df: pd.DataFrame, cache_path: Path) -> None:
        """Save data to cache."""
        if not self.config.cache_enabled:
            return
        
        try:
            df.to_parquet(cache_path, index=False)
            self.logger.debug(f"Saved to cache: {cache_path}")
        except Exception as e:
            self.logger.warning(f"Cache write error: {e}")
    
    def _make_request(
        self, 
        url: str, 
        params: Optional[Dict] = None,
        headers: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Make HTTP request with rate limiting and retries.
        
        Args:
            url: Request URL
            params: Query parameters
            headers: Request headers
        
        Returns:
            JSON response as dictionary
        """
        import requests
        import time
        
        if headers is None:
            headers = {}
        
        if self.config.api_key:
            headers['Authorization'] = f'Bearer {self.config.api_key}'
        
        for attempt in range(self.config.retry_attempts):
            try:
                response = requests.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.config.timeout
                )
                response.raise_for_status()
                
                # Rate limiting
                time.sleep(1.0 / self.config.rate_limit)
                
                return response.json()
                
            except requests.exceptions.RequestException as e:
                self.logger.warning(
                    f"Request failed (attempt {attempt + 1}/{self.config.retry_attempts}): {e}"
                )
                if attempt < self.config.retry_attempts - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
                else:
                    raise
    
    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean data.
        
        Args:
            df: Raw DataFrame
        
        Returns:
            Cleaned DataFrame
        """
        if df.empty:
            return df
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Sort by timestamp if exists
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp')
        
        # Handle missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        
        return df.reset_index(drop=True)


class RateLimiter:
    """Token bucket rate limiter for API calls."""
    
    def __init__(self, rate: float, per: float = 1.0):
        """
        Initialize rate limiter.
        
        Args:
            rate: Number of tokens (requests) allowed
            per: Time period in seconds
        """
        self.rate = rate
        self.per = per
        self.tokens = rate
        self.last_update = datetime.now()
    
    def acquire(self) -> float:
        """
        Acquire a token, waiting if necessary.
        
        Returns:
            Time waited in seconds
        """
        import time
        
        now = datetime.now()
        elapsed = (now - self.last_update).total_seconds()
        self.last_update = now
        
        # Add tokens based on elapsed time
        self.tokens = min(self.rate, self.tokens + elapsed * (self.rate / self.per))
        
        if self.tokens < 1:
            wait_time = (1 - self.tokens) * (self.per / self.rate)
            time.sleep(wait_time)
            self.tokens = 0
            return wait_time
        
        self.tokens -= 1
        return 0.0


class DataValidator:
    """Validates options and market data for quality."""
    
    @staticmethod
    def validate_options_chain(df: pd.DataFrame) -> pd.DataFrame:
        """Validate options chain data."""
        required_cols = [
            'symbol', 'timestamp', 'expiration', 'strike', 
            'option_type', 'bid', 'ask'
        ]
        
        # Check required columns
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Filter invalid data
        df = df[
            (df['strike'] > 0) &
            (df['bid'] >= 0) &
            (df['ask'] >= 0) &
            (df['ask'] >= df['bid']) &
            (df['option_type'].isin(['C', 'P']))
        ]
        
        # Check for reasonable IV values if present
        if 'implied_volatility' in df.columns:
            df = df[
                (df['implied_volatility'] > 0) &
                (df['implied_volatility'] < 5.0)  # 500% max IV
            ]
        
        return df
    
    @staticmethod
    def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        """Validate OHLCV data."""
        required_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Filter invalid data
        df = df[
            (df['high'] >= df['low']) &
            (df['high'] >= df['open']) &
            (df['high'] >= df['close']) &
            (df['low'] <= df['open']) &
            (df['low'] <= df['close']) &
            (df['volume'] >= 0)
        ]
        
        return df
    
    @staticmethod
    def detect_outliers(
        series: pd.Series, 
        method: str = 'iqr',
        threshold: float = 3.0
    ) -> pd.Series:
        """
        Detect outliers in a series.
        
        Args:
            series: Data series
            method: 'iqr' or 'zscore'
            threshold: Threshold for outlier detection
        
        Returns:
            Boolean series marking outliers
        """
        if method == 'iqr':
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            return (series < lower) | (series > upper)
        
        elif method == 'zscore':
            z_scores = np.abs((series - series.mean()) / series.std())
            return z_scores > threshold
        
        else:
            raise ValueError(f"Unknown method: {method}")
