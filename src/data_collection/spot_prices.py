"""
Spot Price Data Collector

Fetches OHLCV data for underlying assets at multiple timeframes.
"""

import os
from datetime import datetime, date, timedelta
from typing import Optional, Dict, List, Union
import pandas as pd
import numpy as np

from .base import (
    DataCollector, DataConfig, DataProvider, 
    TimeFrame, OHLCVData, DataValidator
)


class SpotPriceCollector(DataCollector):
    """Collects OHLCV price data for underlying assets."""
    
    def __init__(
        self,
        symbol: str,
        provider: DataProvider = DataProvider.POLYGON,
        api_key: Optional[str] = None
    ):
        """
        Initialize spot price collector.
        
        Args:
            symbol: Ticker symbol
            provider: Data provider
            api_key: API key
        """
        if api_key is None:
            env_keys = {
                DataProvider.POLYGON: "POLYGON_API_KEY",
                DataProvider.ALPHA_VANTAGE: "ALPHA_VANTAGE_API_KEY"
            }
            api_key = os.getenv(env_keys.get(provider, ""))
        
        config = DataConfig(
            provider=provider,
            api_key=api_key,
            rate_limit=5,
            cache_enabled=True
        )
        
        super().__init__(config)
        self.symbol = symbol.upper()
    
    def fetch(
        self,
        symbol: Optional[str] = None,
        start_date: Union[str, date, datetime] = None,
        end_date: Union[str, date, datetime] = None,
        timeframe: TimeFrame = TimeFrame.DAILY,
        adjusted: bool = True,
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data.
        
        Args:
            symbol: Ticker symbol
            start_date: Start date
            end_date: End date
            timeframe: Data timeframe
            adjusted: Whether to use adjusted prices
        
        Returns:
            DataFrame with OHLCV data
        """
        symbol = symbol or self.symbol
        start = self._parse_date(start_date) if start_date else date.today() - timedelta(days=365)
        end = self._parse_date(end_date) if end_date else date.today()
        
        # Check cache
        cache_path = self._get_cache_path(
            symbol, f"ohlcv_{timeframe.value}", start, end
        )
        cached = self._load_from_cache(cache_path)
        if cached is not None:
            return cached
        
        if self.config.provider == DataProvider.POLYGON:
            df = self._fetch_polygon(symbol, start, end, timeframe, adjusted)
        elif self.config.provider == DataProvider.YAHOO:
            df = self._fetch_yahoo(symbol, start, end, timeframe)
        elif self.config.provider == DataProvider.ALPHA_VANTAGE:
            df = self._fetch_alpha_vantage(symbol, start, end, timeframe)
        else:
            raise ValueError(f"Unsupported provider: {self.config.provider}")
        
        df = DataValidator.validate_ohlcv(df)
        self._save_to_cache(df, cache_path)
        
        return df
    
    def fetch_latest(
        self, 
        symbol: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch latest price data.
        
        Args:
            symbol: Ticker symbol
        
        Returns:
            DataFrame with latest OHLCV data
        """
        symbol = symbol or self.symbol
        return self.fetch(
            symbol=symbol,
            start_date=date.today() - timedelta(days=5),
            end_date=date.today()
        )
    
    def fetch_intraday(
        self,
        symbol: Optional[str] = None,
        timeframe: TimeFrame = TimeFrame.MINUTE_5,
        lookback_days: int = 5
    ) -> pd.DataFrame:
        """
        Fetch intraday data.
        
        Args:
            symbol: Ticker symbol
            timeframe: Intraday timeframe
            lookback_days: Number of days to fetch
        
        Returns:
            DataFrame with intraday OHLCV data
        """
        symbol = symbol or self.symbol
        end = date.today()
        start = end - timedelta(days=lookback_days)
        
        return self.fetch(
            symbol=symbol,
            start_date=start,
            end_date=end,
            timeframe=timeframe
        )
    
    def fetch_multi_timeframe(
        self,
        symbol: Optional[str] = None,
        start_date: Union[str, date, datetime] = None,
        end_date: Union[str, date, datetime] = None,
        timeframes: List[TimeFrame] = None
    ) -> Dict[TimeFrame, pd.DataFrame]:
        """
        Fetch data at multiple timeframes.
        
        Args:
            symbol: Ticker symbol
            start_date: Start date
            end_date: End date
            timeframes: List of timeframes to fetch
        
        Returns:
            Dictionary mapping timeframe to DataFrame
        """
        symbol = symbol or self.symbol
        
        if timeframes is None:
            timeframes = [TimeFrame.MINUTE_5, TimeFrame.HOUR_1, TimeFrame.DAILY]
        
        results = {}
        for tf in timeframes:
            try:
                df = self.fetch(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    timeframe=tf
                )
                results[tf] = df
            except Exception as e:
                self.logger.warning(f"Error fetching {tf.value}: {e}")
        
        return results
    
    # =========================================================================
    # Provider-specific implementations
    # =========================================================================
    
    def _fetch_polygon(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: TimeFrame,
        adjusted: bool
    ) -> pd.DataFrame:
        """Fetch from Polygon.io API."""
        
        # Map timeframe to Polygon parameters
        tf_map = {
            TimeFrame.MINUTE_1: ("minute", 1),
            TimeFrame.MINUTE_5: ("minute", 5),
            TimeFrame.MINUTE_15: ("minute", 15),
            TimeFrame.MINUTE_30: ("minute", 30),
            TimeFrame.HOUR_1: ("hour", 1),
            TimeFrame.HOUR_4: ("hour", 4),
            TimeFrame.DAILY: ("day", 1),
            TimeFrame.WEEKLY: ("week", 1),
            TimeFrame.MONTHLY: ("month", 1)
        }
        
        multiplier_type, multiplier = tf_map.get(timeframe, ("day", 1))
        
        url = (
            f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/"
            f"{multiplier}/{multiplier_type}/{start.strftime('%Y-%m-%d')}/"
            f"{end.strftime('%Y-%m-%d')}"
        )
        
        params = {
            "apiKey": self.config.api_key,
            "adjusted": str(adjusted).lower(),
            "sort": "asc",
            "limit": 50000
        }
        
        response = self._make_request(url, params)
        results = response.get('results', [])
        
        if not results:
            return pd.DataFrame()
        
        records = []
        for bar in results:
            records.append({
                'symbol': symbol,
                'timestamp': datetime.fromtimestamp(bar['t'] / 1000),
                'open': bar['o'],
                'high': bar['h'],
                'low': bar['l'],
                'close': bar['c'],
                'volume': bar['v'],
                'vwap': bar.get('vw'),
                'trades': bar.get('n'),
                'timeframe': timeframe.value
            })
        
        return pd.DataFrame(records)
    
    def _fetch_yahoo(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: TimeFrame
    ) -> pd.DataFrame:
        """Fetch from Yahoo Finance."""
        try:
            import yfinance as yf
        except ImportError:
            self.logger.error("yfinance not installed. Run: pip install yfinance")
            return pd.DataFrame()
        
        # Map timeframe to yfinance interval
        tf_map = {
            TimeFrame.MINUTE_1: "1m",
            TimeFrame.MINUTE_5: "5m",
            TimeFrame.MINUTE_15: "15m",
            TimeFrame.MINUTE_30: "30m",
            TimeFrame.HOUR_1: "1h",
            TimeFrame.DAILY: "1d",
            TimeFrame.WEEKLY: "1wk",
            TimeFrame.MONTHLY: "1mo"
        }
        
        interval = tf_map.get(timeframe, "1d")
        
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=start.strftime('%Y-%m-%d'),
            end=end.strftime('%Y-%m-%d'),
            interval=interval
        )
        
        if df.empty:
            return pd.DataFrame()
        
        df = df.reset_index()
        
        # Standardize column names
        df = df.rename(columns={
            'Date': 'timestamp',
            'Datetime': 'timestamp',
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume'
        })
        
        df['symbol'] = symbol
        df['timeframe'] = timeframe.value
        
        # Select and order columns
        cols = ['symbol', 'timestamp', 'open', 'high', 'low', 'close', 'volume', 'timeframe']
        df = df[[c for c in cols if c in df.columns]]
        
        return df
    
    def _fetch_alpha_vantage(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: TimeFrame
    ) -> pd.DataFrame:
        """Fetch from Alpha Vantage API."""
        
        if timeframe in [TimeFrame.DAILY, TimeFrame.WEEKLY, TimeFrame.MONTHLY]:
            func_map = {
                TimeFrame.DAILY: "TIME_SERIES_DAILY_ADJUSTED",
                TimeFrame.WEEKLY: "TIME_SERIES_WEEKLY_ADJUSTED",
                TimeFrame.MONTHLY: "TIME_SERIES_MONTHLY_ADJUSTED"
            }
            function = func_map[timeframe]
            time_key = {
                TimeFrame.DAILY: "Time Series (Daily)",
                TimeFrame.WEEKLY: "Weekly Adjusted Time Series",
                TimeFrame.MONTHLY: "Monthly Adjusted Time Series"
            }[timeframe]
        else:
            interval_map = {
                TimeFrame.MINUTE_1: "1min",
                TimeFrame.MINUTE_5: "5min",
                TimeFrame.MINUTE_15: "15min",
                TimeFrame.MINUTE_30: "30min",
                TimeFrame.HOUR_1: "60min"
            }
            function = "TIME_SERIES_INTRADAY"
            time_key = f"Time Series ({interval_map.get(timeframe, '5min')})"
        
        url = "https://www.alphavantage.co/query"
        params = {
            "function": function,
            "symbol": symbol,
            "apikey": self.config.api_key,
            "outputsize": "full"
        }
        
        if function == "TIME_SERIES_INTRADAY":
            params["interval"] = interval_map.get(timeframe, "5min")
        
        response = self._make_request(url, params)
        time_series = response.get(time_key, {})
        
        if not time_series:
            return pd.DataFrame()
        
        records = []
        for date_str, values in time_series.items():
            try:
                ts = datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')
            except ValueError:
                ts = datetime.strptime(date_str, '%Y-%m-%d')
            
            if start <= ts.date() <= end:
                records.append({
                    'symbol': symbol,
                    'timestamp': ts,
                    'open': float(values.get('1. open', 0)),
                    'high': float(values.get('2. high', 0)),
                    'low': float(values.get('3. low', 0)),
                    'close': float(values.get('4. close', 0)),
                    'volume': int(values.get('5. volume', 0)),
                    'timeframe': timeframe.value
                })
        
        df = pd.DataFrame(records)
        return df.sort_values('timestamp').reset_index(drop=True)
    
    # =========================================================================
    # Analysis methods
    # =========================================================================
    
    def calculate_returns(
        self,
        df: pd.DataFrame,
        periods: List[int] = None
    ) -> pd.DataFrame:
        """
        Calculate returns at various horizons.
        
        Args:
            df: OHLCV DataFrame
            periods: List of return periods
        
        Returns:
            DataFrame with return columns added
        """
        if periods is None:
            periods = [1, 5, 10, 21, 63]  # 1d, 1w, 2w, 1m, 3m
        
        df = df.copy()
        
        for period in periods:
            df[f'return_{period}d'] = df['close'].pct_change(period)
            df[f'log_return_{period}d'] = np.log(df['close'] / df['close'].shift(period))
        
        return df
    
    def calculate_volatility(
        self,
        df: pd.DataFrame,
        windows: List[int] = None,
        annualize: bool = True
    ) -> pd.DataFrame:
        """
        Calculate historical volatility.
        
        Args:
            df: OHLCV DataFrame
            windows: Rolling window sizes
            annualize: Whether to annualize volatility
        
        Returns:
            DataFrame with volatility columns
        """
        if windows is None:
            windows = [5, 10, 21, 63]  # 1w, 2w, 1m, 3m
        
        df = df.copy()
        
        # Calculate log returns if not present
        if 'log_return_1d' not in df.columns:
            df['log_return_1d'] = np.log(df['close'] / df['close'].shift(1))
        
        factor = np.sqrt(252) if annualize else 1
        
        for window in windows:
            df[f'hv_{window}d'] = df['log_return_1d'].rolling(window).std() * factor
        
        # Parkinson volatility (using high/low)
        for window in windows:
            log_hl = np.log(df['high'] / df['low'])
            parkinson = np.sqrt(1 / (4 * np.log(2)) * (log_hl ** 2))
            df[f'parkinson_vol_{window}d'] = parkinson.rolling(window).mean() * factor
        
        # Garman-Klass volatility
        for window in windows:
            log_hl = np.log(df['high'] / df['low']) ** 2
            log_co = np.log(df['close'] / df['open']) ** 2
            gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
            df[f'gk_vol_{window}d'] = np.sqrt(gk.rolling(window).mean()) * factor
        
        return df
    
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate common technical indicators.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            DataFrame with technical indicator columns
        """
        df = df.copy()
        
        # Simple Moving Averages
        for period in [10, 20, 50, 200]:
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
        
        # Exponential Moving Averages
        for period in [12, 26, 50]:
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['rsi_14'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + 2 * bb_std
        df['bb_lower'] = df['bb_middle'] - 2 * bb_std
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_pct'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr_14'] = true_range.rolling(14).mean()
        
        # Volume indicators
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']
        
        return df
