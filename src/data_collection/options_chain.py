"""
Options Chain Data Collector

Fetches historical and real-time options chain data from various providers.
"""

import os
from datetime import datetime, date, timedelta
from typing import Optional, Dict, List, Any, Union
import pandas as pd
import numpy as np

from .base import (
    DataCollector, DataConfig, DataProvider, 
    OptionsChainData, DataValidator
)


class OptionsChainCollector(DataCollector):
    """Collects options chain data from various providers."""
    
    # Provider-specific endpoints
    ENDPOINTS = {
        DataProvider.POLYGON: "https://api.polygon.io/v3/reference/options/contracts",
        DataProvider.TRADIER: "https://api.tradier.com/v1/markets/options/chains",
        DataProvider.YAHOO: "https://query1.finance.yahoo.com/v7/finance/options",
    }
    
    def __init__(
        self, 
        symbol: str,
        provider: DataProvider = DataProvider.POLYGON,
        api_key: Optional[str] = None
    ):
        """
        Initialize options chain collector.
        
        Args:
            symbol: Underlying ticker symbol
            provider: Data provider to use
            api_key: API key (can also be set via environment variable)
        """
        # Get API key from env if not provided
        if api_key is None:
            env_keys = {
                DataProvider.POLYGON: "POLYGON_API_KEY",
                DataProvider.TRADIER: "TRADIER_API_KEY",
                DataProvider.ALPHA_VANTAGE: "ALPHA_VANTAGE_API_KEY"
            }
            api_key = os.getenv(env_keys.get(provider, ""))
        
        config = DataConfig(
            provider=provider,
            api_key=api_key,
            base_url=self.ENDPOINTS.get(provider),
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
        expiration_date: Optional[Union[str, date]] = None,
        strike_range: Optional[tuple] = None,
        option_type: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch options chain data.
        
        Args:
            symbol: Ticker symbol (uses instance symbol if not provided)
            start_date: Start date for historical data
            end_date: End date for historical data
            expiration_date: Specific expiration to fetch
            strike_range: (min_strike, max_strike) filter
            option_type: 'C' for calls, 'P' for puts, None for both
        
        Returns:
            DataFrame with options chain data
        """
        symbol = symbol or self.symbol
        
        if self.config.provider == DataProvider.POLYGON:
            return self._fetch_polygon(
                symbol, start_date, end_date, 
                expiration_date, strike_range, option_type
            )
        elif self.config.provider == DataProvider.TRADIER:
            return self._fetch_tradier(
                symbol, expiration_date, strike_range, option_type
            )
        elif self.config.provider == DataProvider.YAHOO:
            return self._fetch_yahoo(symbol, expiration_date)
        else:
            raise ValueError(f"Unsupported provider: {self.config.provider}")
    
    def fetch_latest(
        self, 
        symbol: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch current options chain snapshot.
        
        Args:
            symbol: Ticker symbol
        
        Returns:
            DataFrame with latest options data
        """
        symbol = symbol or self.symbol
        return self.fetch(symbol=symbol, start_date=date.today(), **kwargs)
    
    def fetch_historical(
        self,
        start_date: Union[str, date, datetime],
        end_date: Union[str, date, datetime],
        expirations: Optional[List[date]] = None,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Fetch historical options chain snapshots.
        
        Args:
            start_date: Start date
            end_date: End date
            expirations: List of expirations to fetch (None = all)
            save_path: Path to save data
        
        Returns:
            DataFrame with historical options data
        """
        start = self._parse_date(start_date)
        end = self._parse_date(end_date)
        
        # Check cache first
        cache_path = self._get_cache_path(self.symbol, "options_chain", start, end)
        cached = self._load_from_cache(cache_path)
        if cached is not None:
            return cached
        
        all_data = []
        current_date = start
        
        while current_date <= end:
            try:
                self.logger.info(f"Fetching options for {self.symbol} on {current_date}")
                
                df = self.fetch(
                    symbol=self.symbol,
                    start_date=current_date,
                    end_date=current_date
                )
                
                if not df.empty:
                    df['snapshot_date'] = current_date
                    all_data.append(df)
                    
            except Exception as e:
                self.logger.warning(f"Error fetching {current_date}: {e}")
            
            current_date += timedelta(days=1)
        
        if not all_data:
            return pd.DataFrame()
        
        result = pd.concat(all_data, ignore_index=True)
        result = DataValidator.validate_options_chain(result)
        
        # Save to cache
        self._save_to_cache(result, cache_path)
        
        if save_path:
            result.to_parquet(save_path, index=False)
            self.logger.info(f"Saved data to {save_path}")
        
        return result
    
    def get_expirations(self, symbol: Optional[str] = None) -> List[date]:
        """
        Get available expiration dates.
        
        Args:
            symbol: Ticker symbol
        
        Returns:
            List of available expiration dates
        """
        symbol = symbol or self.symbol
        
        if self.config.provider == DataProvider.POLYGON:
            url = f"https://api.polygon.io/v3/reference/options/contracts"
            params = {
                "underlying_ticker": symbol,
                "apiKey": self.config.api_key,
                "limit": 1000
            }
            
            response = self._make_request(url, params)
            results = response.get('results', [])
            
            expirations = set()
            for contract in results:
                exp_str = contract.get('expiration_date')
                if exp_str:
                    expirations.add(datetime.strptime(exp_str, '%Y-%m-%d').date())
            
            return sorted(list(expirations))
        
        elif self.config.provider == DataProvider.TRADIER:
            url = "https://api.tradier.com/v1/markets/options/expirations"
            params = {"symbol": symbol}
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Accept": "application/json"
            }
            
            response = self._make_request(url, params, headers)
            dates = response.get('expirations', {}).get('date', [])
            
            return [datetime.strptime(d, '%Y-%m-%d').date() for d in dates]
        
        elif self.config.provider == DataProvider.YAHOO:
            df = self._fetch_yahoo(symbol)
            if 'expiration' in df.columns:
                return sorted(df['expiration'].unique().tolist())
            return []
        
        return []
    
    def get_strikes(
        self, 
        expiration: Union[str, date],
        symbol: Optional[str] = None
    ) -> List[float]:
        """
        Get available strikes for an expiration.
        
        Args:
            expiration: Expiration date
            symbol: Ticker symbol
        
        Returns:
            List of available strikes
        """
        symbol = symbol or self.symbol
        exp_date = self._parse_date(expiration)
        
        df = self.fetch(symbol=symbol, expiration_date=exp_date)
        
        if 'strike' in df.columns:
            return sorted(df['strike'].unique().tolist())
        return []
    
    # =========================================================================
    # Provider-specific implementations
    # =========================================================================
    
    def _fetch_polygon(
        self,
        symbol: str,
        start_date: Optional[Union[str, date, datetime]],
        end_date: Optional[Union[str, date, datetime]],
        expiration_date: Optional[Union[str, date]],
        strike_range: Optional[tuple],
        option_type: Optional[str]
    ) -> pd.DataFrame:
        """Fetch from Polygon.io API."""
        url = "https://api.polygon.io/v3/reference/options/contracts"
        
        params = {
            "underlying_ticker": symbol,
            "apiKey": self.config.api_key,
            "limit": 1000,
            "order": "asc",
            "sort": "expiration_date"
        }
        
        if expiration_date:
            exp = self._parse_date(expiration_date)
            params["expiration_date"] = exp.strftime('%Y-%m-%d')
        
        if option_type:
            params["contract_type"] = "call" if option_type == 'C' else "put"
        
        all_contracts = []
        
        while url:
            response = self._make_request(url, params)
            results = response.get('results', [])
            all_contracts.extend(results)
            
            # Handle pagination
            next_url = response.get('next_url')
            if next_url:
                url = next_url
                params = {"apiKey": self.config.api_key}
            else:
                url = None
        
        if not all_contracts:
            return pd.DataFrame()
        
        # Convert to DataFrame
        records = []
        for contract in all_contracts:
            record = {
                'symbol': symbol,
                'contract_symbol': contract.get('ticker'),
                'expiration': datetime.strptime(
                    contract.get('expiration_date'), '%Y-%m-%d'
                ).date(),
                'strike': contract.get('strike_price'),
                'option_type': 'C' if contract.get('contract_type') == 'call' else 'P',
                'timestamp': datetime.now()
            }
            records.append(record)
        
        df = pd.DataFrame(records)
        
        # Apply strike range filter
        if strike_range:
            df = df[
                (df['strike'] >= strike_range[0]) &
                (df['strike'] <= strike_range[1])
            ]
        
        return df
    
    def _fetch_tradier(
        self,
        symbol: str,
        expiration_date: Optional[Union[str, date]],
        strike_range: Optional[tuple],
        option_type: Optional[str]
    ) -> pd.DataFrame:
        """Fetch from Tradier API."""
        url = "https://api.tradier.com/v1/markets/options/chains"
        
        params = {"symbol": symbol, "greeks": "true"}
        
        if expiration_date:
            exp = self._parse_date(expiration_date)
            params["expiration"] = exp.strftime('%Y-%m-%d')
        
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Accept": "application/json"
        }
        
        response = self._make_request(url, params, headers)
        options = response.get('options', {}).get('option', [])
        
        if not options:
            return pd.DataFrame()
        
        records = []
        for opt in options:
            greeks = opt.get('greeks', {})
            record = {
                'symbol': symbol,
                'contract_symbol': opt.get('symbol'),
                'expiration': datetime.strptime(
                    opt.get('expiration_date'), '%Y-%m-%d'
                ).date(),
                'strike': opt.get('strike'),
                'option_type': opt.get('option_type', '')[0].upper(),
                'bid': opt.get('bid', 0),
                'ask': opt.get('ask', 0),
                'last': opt.get('last', 0),
                'volume': opt.get('volume', 0),
                'open_interest': opt.get('open_interest', 0),
                'implied_volatility': greeks.get('mid_iv', 0),
                'delta': greeks.get('delta', 0),
                'gamma': greeks.get('gamma', 0),
                'theta': greeks.get('theta', 0),
                'vega': greeks.get('vega', 0),
                'rho': greeks.get('rho', 0),
                'timestamp': datetime.now()
            }
            records.append(record)
        
        df = pd.DataFrame(records)
        
        # Apply filters
        if strike_range:
            df = df[
                (df['strike'] >= strike_range[0]) &
                (df['strike'] <= strike_range[1])
            ]
        
        if option_type:
            df = df[df['option_type'] == option_type]
        
        return df
    
    def _fetch_yahoo(
        self,
        symbol: str,
        expiration_date: Optional[Union[str, date]] = None
    ) -> pd.DataFrame:
        """Fetch from Yahoo Finance API."""
        try:
            import yfinance as yf
        except ImportError:
            self.logger.error("yfinance not installed. Run: pip install yfinance")
            return pd.DataFrame()
        
        ticker = yf.Ticker(symbol)
        
        try:
            # Get available expirations
            expirations = ticker.options
            
            if not expirations:
                return pd.DataFrame()
            
            # Filter to specific expiration if provided
            if expiration_date:
                exp = self._parse_date(expiration_date)
                exp_str = exp.strftime('%Y-%m-%d')
                if exp_str in expirations:
                    expirations = [exp_str]
                else:
                    # Find closest expiration
                    closest = min(expirations, key=lambda x: abs(
                        datetime.strptime(x, '%Y-%m-%d').date() - exp
                    ))
                    expirations = [closest]
            
            all_options = []
            
            for exp in expirations:
                opt_chain = ticker.option_chain(exp)
                
                # Process calls
                calls = opt_chain.calls.copy()
                calls['option_type'] = 'C'
                
                # Process puts
                puts = opt_chain.puts.copy()
                puts['option_type'] = 'P'
                
                combined = pd.concat([calls, puts], ignore_index=True)
                combined['expiration'] = datetime.strptime(exp, '%Y-%m-%d').date()
                combined['symbol'] = symbol
                
                all_options.append(combined)
            
            if not all_options:
                return pd.DataFrame()
            
            df = pd.concat(all_options, ignore_index=True)
            
            # Standardize column names
            column_mapping = {
                'contractSymbol': 'contract_symbol',
                'lastPrice': 'last',
                'openInterest': 'open_interest',
                'impliedVolatility': 'implied_volatility'
            }
            df = df.rename(columns=column_mapping)
            df['timestamp'] = datetime.now()
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching Yahoo data: {e}")
            return pd.DataFrame()
    
    # =========================================================================
    # Data enrichment methods
    # =========================================================================
    
    def enrich_with_greeks(
        self,
        df: pd.DataFrame,
        spot_price: float,
        risk_free_rate: float = 0.05
    ) -> pd.DataFrame:
        """
        Calculate Greeks for options without them.
        
        Args:
            df: Options chain DataFrame
            spot_price: Current underlying price
            risk_free_rate: Risk-free interest rate
        
        Returns:
            DataFrame with Greeks columns added
        """
        from scipy.stats import norm
        
        df = df.copy()
        
        for idx, row in df.iterrows():
            if pd.isna(row.get('delta')) or pd.isna(row.get('implied_volatility')):
                continue
            
            S = spot_price
            K = row['strike']
            T = (row['expiration'] - date.today()).days / 365.0
            r = risk_free_rate
            sigma = row['implied_volatility']
            
            if T <= 0 or sigma <= 0:
                continue
            
            d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            
            if row['option_type'] == 'C':
                df.loc[idx, 'delta'] = norm.cdf(d1)
            else:
                df.loc[idx, 'delta'] = norm.cdf(d1) - 1
            
            df.loc[idx, 'gamma'] = norm.pdf(d1) / (S * sigma * np.sqrt(T))
            df.loc[idx, 'theta'] = (
                -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
            ) / 365
            df.loc[idx, 'vega'] = S * np.sqrt(T) * norm.pdf(d1) / 100
        
        return df
    
    def calculate_moneyness(
        self,
        df: pd.DataFrame,
        spot_price: float
    ) -> pd.DataFrame:
        """
        Calculate moneyness metrics for options.
        
        Args:
            df: Options chain DataFrame
            spot_price: Current underlying price
        
        Returns:
            DataFrame with moneyness columns added
        """
        df = df.copy()
        
        df['moneyness'] = df['strike'] / spot_price
        df['log_moneyness'] = np.log(df['moneyness'])
        
        # ITM, ATM, OTM classification
        def classify_moneyness(row):
            if row['option_type'] == 'C':
                if row['moneyness'] < 0.97:
                    return 'ITM'
                elif row['moneyness'] > 1.03:
                    return 'OTM'
                else:
                    return 'ATM'
            else:  # Put
                if row['moneyness'] > 1.03:
                    return 'ITM'
                elif row['moneyness'] < 0.97:
                    return 'OTM'
                else:
                    return 'ATM'
        
        df['moneyness_class'] = df.apply(classify_moneyness, axis=1)
        
        return df
