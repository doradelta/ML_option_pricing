"""
Macroeconomic Data Collector

Fetches VIX, interest rates, sector ETFs, and other macro indicators.
"""

import os
from datetime import datetime, date, timedelta
from typing import Optional, Dict, List, Union
import pandas as pd
import numpy as np

from .base import DataCollector, DataConfig, DataProvider


class MacroDataCollector(DataCollector):
    """Collects macroeconomic and market-wide indicators."""
    
    # Key macro tickers
    MACRO_TICKERS = {
        # Volatility indices
        'VIX': '^VIX',          # CBOE Volatility Index
        'VIX9D': '^VIX9D',      # 9-day VIX
        'VIX3M': '^VIX3M',      # 3-month VIX
        'VIX6M': '^VIX6M',      # 6-month VIX
        'VVIX': '^VVIX',        # VIX of VIX
        
        # Market indices
        'SPX': '^GSPC',         # S&P 500
        'NDX': '^NDX',          # Nasdaq 100
        'RUT': '^RUT',          # Russell 2000
        'DJI': '^DJI',          # Dow Jones
        
        # Sector ETFs
        'XLF': 'XLF',           # Financials
        'XLK': 'XLK',           # Technology
        'XLE': 'XLE',           # Energy
        'XLV': 'XLV',           # Healthcare
        'XLI': 'XLI',           # Industrials
        'XLP': 'XLP',           # Consumer Staples
        'XLY': 'XLY',           # Consumer Discretionary
        'XLU': 'XLU',           # Utilities
        'XLB': 'XLB',           # Materials
        'XLRE': 'XLRE',         # Real Estate
        
        # Rates proxies
        'TLT': 'TLT',           # 20+ Year Treasury ETF
        'IEF': 'IEF',           # 7-10 Year Treasury ETF
        'SHY': 'SHY',           # 1-3 Year Treasury ETF
        'HYG': 'HYG',           # High Yield Corporate Bonds
        
        # Commodities
        'GLD': 'GLD',           # Gold
        'USO': 'USO',           # Oil
        'UNG': 'UNG',           # Natural Gas
        
        # Currency
        'UUP': 'UUP',           # US Dollar Index
    }
    
    # FRED series for economic data
    FRED_SERIES = {
        'DFF': 'Federal Funds Rate',
        'DGS2': '2-Year Treasury Rate',
        'DGS10': '10-Year Treasury Rate',
        'DGS30': '30-Year Treasury Rate',
        'T10Y2Y': '10Y-2Y Spread',
        'BAMLH0A0HYM2': 'High Yield Spread',
        'VIXCLS': 'VIX Close',
        'UMCSENT': 'Consumer Sentiment',
        'UNRATE': 'Unemployment Rate',
        'CPIAUCSL': 'CPI',
    }
    
    def __init__(
        self,
        provider: DataProvider = DataProvider.YAHOO,
        api_key: Optional[str] = None
    ):
        """
        Initialize macro data collector.
        
        Args:
            provider: Data provider
            api_key: API key (required for FRED)
        """
        if api_key is None:
            api_key = os.getenv("FRED_API_KEY", "")
        
        config = DataConfig(
            provider=provider,
            api_key=api_key,
            rate_limit=5,
            cache_enabled=True
        )
        
        super().__init__(config)
    
    def fetch(
        self,
        symbol: str,
        start_date: Union[str, date, datetime] = None,
        end_date: Union[str, date, datetime] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch macro indicator data.
        
        Args:
            symbol: Indicator symbol or key from MACRO_TICKERS
            start_date: Start date
            end_date: End date
        
        Returns:
            DataFrame with indicator data
        """
        start = self._parse_date(start_date) if start_date else date.today() - timedelta(days=365)
        end = self._parse_date(end_date) if end_date else date.today()
        
        # Resolve symbol alias
        ticker = self.MACRO_TICKERS.get(symbol.upper(), symbol)
        
        if self.config.provider == DataProvider.YAHOO:
            return self._fetch_yahoo(ticker, start, end)
        elif self.config.provider == DataProvider.FRED:
            return self._fetch_fred(symbol, start, end)
        else:
            raise ValueError(f"Unsupported provider: {self.config.provider}")
    
    def fetch_latest(
        self, 
        symbol: str,
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch latest macro data.
        
        Args:
            symbol: Indicator symbol
        
        Returns:
            DataFrame with latest data
        """
        return self.fetch(
            symbol=symbol,
            start_date=date.today() - timedelta(days=10),
            end_date=date.today()
        )
    
    def fetch_vix_term_structure(self) -> pd.DataFrame:
        """
        Fetch VIX term structure (9D, 30D, 3M, 6M).
        
        Returns:
            DataFrame with VIX term structure
        """
        vix_tickers = ['VIX9D', 'VIX', 'VIX3M', 'VIX6M']
        
        data = {}
        for ticker in vix_tickers:
            try:
                df = self.fetch_latest(ticker)
                if not df.empty:
                    data[ticker] = df['close'].iloc[-1]
            except Exception as e:
                self.logger.warning(f"Error fetching {ticker}: {e}")
        
        if not data:
            return pd.DataFrame()
        
        result = pd.DataFrame([{
            'timestamp': datetime.now(),
            **data
        }])
        
        # Calculate term structure metrics
        if 'VIX' in data and 'VIX3M' in data:
            result['vix_term_structure'] = data['VIX3M'] - data['VIX']
            result['vix_contango'] = int(data['VIX3M'] > data['VIX'])
        
        if 'VIX9D' in data and 'VIX' in data:
            result['vix_front_spread'] = data['VIX'] - data['VIX9D']
        
        return result
    
    def fetch_all_sectors(
        self,
        start_date: Union[str, date, datetime] = None,
        end_date: Union[str, date, datetime] = None
    ) -> pd.DataFrame:
        """
        Fetch all sector ETF data.
        
        Args:
            start_date: Start date
            end_date: End date
        
        Returns:
            DataFrame with sector returns
        """
        sector_tickers = ['XLF', 'XLK', 'XLE', 'XLV', 'XLI', 'XLP', 'XLY', 'XLU', 'XLB', 'XLRE']
        
        all_data = []
        for ticker in sector_tickers:
            try:
                df = self.fetch(ticker, start_date, end_date)
                if not df.empty:
                    df['sector'] = ticker
                    all_data.append(df)
            except Exception as e:
                self.logger.warning(f"Error fetching {ticker}: {e}")
        
        if not all_data:
            return pd.DataFrame()
        
        return pd.concat(all_data, ignore_index=True)
    
    def fetch_interest_rates(
        self,
        start_date: Union[str, date, datetime] = None,
        end_date: Union[str, date, datetime] = None
    ) -> pd.DataFrame:
        """
        Fetch interest rate data from FRED.
        
        Args:
            start_date: Start date
            end_date: End date
        
        Returns:
            DataFrame with interest rates
        """
        rate_series = ['DFF', 'DGS2', 'DGS10', 'DGS30', 'T10Y2Y']
        
        if self.config.provider != DataProvider.FRED:
            self.logger.warning("Interest rate data requires FRED provider")
            return pd.DataFrame()
        
        all_data = {}
        for series in rate_series:
            try:
                df = self._fetch_fred(series, 
                                     self._parse_date(start_date) if start_date else date.today() - timedelta(days=365),
                                     self._parse_date(end_date) if end_date else date.today())
                if not df.empty:
                    all_data[series] = df.set_index('date')['value']
            except Exception as e:
                self.logger.warning(f"Error fetching {series}: {e}")
        
        if not all_data:
            return pd.DataFrame()
        
        result = pd.DataFrame(all_data)
        result = result.reset_index()
        
        return result
    
    # =========================================================================
    # Provider-specific implementations
    # =========================================================================
    
    def _fetch_yahoo(
        self,
        ticker: str,
        start: date,
        end: date
    ) -> pd.DataFrame:
        """Fetch from Yahoo Finance."""
        try:
            import yfinance as yf
        except ImportError:
            self.logger.error("yfinance not installed")
            return pd.DataFrame()
        
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(
                start=start.strftime('%Y-%m-%d'),
                end=end.strftime('%Y-%m-%d')
            )
            
            if df.empty:
                return pd.DataFrame()
            
            df = df.reset_index()
            df = df.rename(columns={
                'Date': 'timestamp',
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            })
            
            df['symbol'] = ticker
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching {ticker}: {e}")
            return pd.DataFrame()
    
    def _fetch_fred(
        self,
        series_id: str,
        start: date,
        end: date
    ) -> pd.DataFrame:
        """Fetch from FRED API."""
        url = "https://api.stlouisfed.org/fred/series/observations"
        
        params = {
            "series_id": series_id,
            "api_key": self.config.api_key,
            "file_type": "json",
            "observation_start": start.strftime('%Y-%m-%d'),
            "observation_end": end.strftime('%Y-%m-%d')
        }
        
        try:
            response = self._make_request(url, params)
            observations = response.get('observations', [])
            
            if not observations:
                return pd.DataFrame()
            
            records = []
            for obs in observations:
                try:
                    value = float(obs['value'])
                except ValueError:
                    continue
                
                records.append({
                    'date': datetime.strptime(obs['date'], '%Y-%m-%d').date(),
                    'value': value,
                    'series_id': series_id
                })
            
            return pd.DataFrame(records)
            
        except Exception as e:
            self.logger.error(f"Error fetching FRED {series_id}: {e}")
            return pd.DataFrame()
    
    # =========================================================================
    # Analysis methods
    # =========================================================================
    
    def calculate_market_regime(
        self,
        lookback_days: int = 252
    ) -> Dict[str, any]:
        """
        Determine current market regime based on macro indicators.
        
        Args:
            lookback_days: Historical lookback period
        
        Returns:
            Dictionary with regime classification
        """
        end = date.today()
        start = end - timedelta(days=lookback_days)
        
        regime = {
            'timestamp': datetime.now(),
            'volatility_regime': None,
            'trend_regime': None,
            'rate_regime': None,
            'risk_regime': None
        }
        
        # Volatility regime
        try:
            vix_df = self.fetch('VIX', start, end)
            if not vix_df.empty:
                current_vix = vix_df['close'].iloc[-1]
                vix_percentile = (vix_df['close'] < current_vix).mean() * 100
                
                if current_vix < 15:
                    regime['volatility_regime'] = 'low'
                elif current_vix < 20:
                    regime['volatility_regime'] = 'normal'
                elif current_vix < 30:
                    regime['volatility_regime'] = 'elevated'
                else:
                    regime['volatility_regime'] = 'high'
                
                regime['vix_level'] = current_vix
                regime['vix_percentile'] = vix_percentile
        except Exception as e:
            self.logger.warning(f"Error calculating volatility regime: {e}")
        
        # Trend regime
        try:
            spx_df = self.fetch('SPX', start, end)
            if not spx_df.empty:
                current_price = spx_df['close'].iloc[-1]
                sma_50 = spx_df['close'].rolling(50).mean().iloc[-1]
                sma_200 = spx_df['close'].rolling(200).mean().iloc[-1]
                
                if current_price > sma_50 > sma_200:
                    regime['trend_regime'] = 'strong_uptrend'
                elif current_price > sma_200:
                    regime['trend_regime'] = 'uptrend'
                elif current_price < sma_50 < sma_200:
                    regime['trend_regime'] = 'strong_downtrend'
                elif current_price < sma_200:
                    regime['trend_regime'] = 'downtrend'
                else:
                    regime['trend_regime'] = 'ranging'
                
                regime['price_vs_sma50'] = (current_price / sma_50 - 1) * 100
                regime['price_vs_sma200'] = (current_price / sma_200 - 1) * 100
        except Exception as e:
            self.logger.warning(f"Error calculating trend regime: {e}")
        
        # VIX term structure regime
        try:
            vix_term = self.fetch_vix_term_structure()
            if not vix_term.empty:
                if 'vix_contango' in vix_term.columns:
                    regime['vix_in_contango'] = bool(vix_term['vix_contango'].iloc[0])
                if 'vix_term_structure' in vix_term.columns:
                    regime['vix_term_spread'] = vix_term['vix_term_structure'].iloc[0]
        except Exception as e:
            self.logger.warning(f"Error calculating VIX term structure: {e}")
        
        return regime
    
    def calculate_sector_rotation(
        self,
        lookback_days: int = 21
    ) -> pd.DataFrame:
        """
        Calculate sector rotation signals.
        
        Args:
            lookback_days: Period for rotation analysis
        
        Returns:
            DataFrame with sector momentum rankings
        """
        end = date.today()
        start = end - timedelta(days=lookback_days * 2)
        
        sector_df = self.fetch_all_sectors(start, end)
        
        if sector_df.empty:
            return pd.DataFrame()
        
        # Calculate returns for each sector
        results = []
        for sector in sector_df['sector'].unique():
            sector_data = sector_df[sector_df['sector'] == sector].copy()
            sector_data = sector_data.sort_values('timestamp')
            
            if len(sector_data) < lookback_days:
                continue
            
            current_price = sector_data['close'].iloc[-1]
            past_price = sector_data['close'].iloc[-lookback_days]
            
            momentum = (current_price / past_price - 1) * 100
            
            results.append({
                'sector': sector,
                'current_price': current_price,
                'momentum_pct': momentum,
                'volume_avg': sector_data['volume'].tail(lookback_days).mean()
            })
        
        result_df = pd.DataFrame(results)
        
        if not result_df.empty:
            result_df['momentum_rank'] = result_df['momentum_pct'].rank(ascending=False)
            result_df = result_df.sort_values('momentum_rank')
        
        return result_df
    
    def calculate_correlation_matrix(
        self,
        tickers: List[str] = None,
        lookback_days: int = 60
    ) -> pd.DataFrame:
        """
        Calculate correlation matrix for multiple assets.
        
        Args:
            tickers: List of tickers (uses sector ETFs if None)
            lookback_days: Lookback period
        
        Returns:
            Correlation matrix DataFrame
        """
        if tickers is None:
            tickers = ['SPY', 'XLF', 'XLK', 'XLE', 'TLT', 'GLD', 'VIX']
        
        end = date.today()
        start = end - timedelta(days=lookback_days * 2)
        
        # Fetch all data
        price_data = {}
        for ticker in tickers:
            try:
                df = self.fetch(ticker, start, end)
                if not df.empty:
                    df = df.set_index('timestamp')['close']
                    price_data[ticker] = df
            except Exception as e:
                self.logger.warning(f"Error fetching {ticker}: {e}")
        
        if len(price_data) < 2:
            return pd.DataFrame()
        
        # Create price DataFrame and calculate returns
        prices = pd.DataFrame(price_data)
        returns = prices.pct_change().dropna()
        
        # Calculate correlation
        corr_matrix = returns.corr()
        
        return corr_matrix
