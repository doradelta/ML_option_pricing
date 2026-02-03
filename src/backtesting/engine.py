"""
Backtest Engine

Main backtesting engine for options strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import warnings

from .positions import Position, OptionLeg, PositionManager, OptionType, PositionSide
from .execution import ExecutionSimulator, SlippageModel, CommissionModel
from .greeks import GreeksMonitor, GreeksRisk, BlackScholesGreeks
from .metrics import PerformanceMetrics, RiskMetrics, TradeResult, StrategyAnalyzer


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    # Capital
    initial_capital: float = 100000
    
    # Risk management
    max_positions: int = 10
    max_position_size: float = 0.10  # % of capital
    max_portfolio_delta: float = 100
    max_portfolio_vega: float = 500
    
    # Execution
    use_realistic_execution: bool = True
    slippage_model: str = 'spread'  # 'fixed', 'spread', 'volume'
    commission_per_contract: float = 0.65
    
    # Exit rules
    profit_target_pct: float = 50  # Exit at 50% of max profit
    stop_loss_pct: float = 200  # Exit at 200% of credit received
    min_dte_exit: int = 7  # Exit before expiration
    
    # Delta hedging
    delta_hedge_enabled: bool = False
    delta_hedge_threshold: float = 20
    
    # Data
    start_date: datetime = None
    end_date: datetime = None
    
    # Misc
    random_seed: int = 42
    verbose: int = 1


class BacktestEngine:
    """
    Main engine for backtesting options strategies.
    """
    
    def __init__(self, config: BacktestConfig = None):
        """
        Initialize BacktestEngine.
        
        Args:
            config: BacktestConfig object
        """
        self.config = config or BacktestConfig()
        
        # Position management
        self.position_manager = PositionManager(
            initial_capital=self.config.initial_capital,
            max_positions=self.config.max_positions,
            max_delta_exposure=self.config.max_portfolio_delta,
            max_position_size=self.config.max_position_size
        )
        
        # Execution
        self.execution_simulator = self._setup_execution()
        
        # Greeks monitoring
        self.greeks_monitor = GreeksMonitor(
            risk_limits=GreeksRisk(
                max_delta=self.config.max_portfolio_delta,
                max_vega=self.config.max_portfolio_vega,
                delta_hedge_threshold=self.config.delta_hedge_threshold
            )
        )
        
        # Results
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.trade_results: List[TradeResult] = []
        self.signals: List[Dict[str, Any]] = []
        self.daily_stats: List[Dict[str, Any]] = []
        
        # Strategy callbacks
        self.entry_conditions: Dict[str, Callable] = {}
        self.exit_conditions: Dict[str, Callable] = {}
    
    def _setup_execution(self) -> ExecutionSimulator:
        """Set up execution simulator."""
        from .execution import (
            FixedSlippageModel, SpreadSlippageModel, VolumeSlippageModel,
            PerContractCommission
        )
        
        # Slippage model
        slippage_type = self.config.slippage_model.lower()
        if slippage_type == 'fixed':
            slippage_model = FixedSlippageModel()
        elif slippage_type == 'volume':
            slippage_model = VolumeSlippageModel()
        else:
            slippage_model = SpreadSlippageModel()
        
        # Commission model
        commission_model = PerContractCommission(
            commission_per_contract=self.config.commission_per_contract
        )
        
        return ExecutionSimulator(
            slippage_model=slippage_model,
            commission_model=commission_model
        )
    
    def register_strategy(
        self,
        name: str,
        entry_condition: Callable,
        exit_condition: Callable = None
    ) -> None:
        """
        Register a strategy with entry and exit conditions.
        
        Args:
            name: Strategy name
            entry_condition: Function that returns True if should enter
            exit_condition: Function that returns True if should exit
        """
        self.entry_conditions[name] = entry_condition
        if exit_condition:
            self.exit_conditions[name] = exit_condition
    
    def run(
        self,
        price_data: pd.DataFrame,
        options_data: pd.DataFrame,
        signals: pd.DataFrame = None,
        iv_data: pd.DataFrame = None
    ) -> Dict[str, Any]:
        """
        Run the backtest.
        
        Args:
            price_data: Underlying OHLCV data (DatetimeIndex)
            options_data: Options chain data
            signals: ML model signals (optional)
            iv_data: Implied volatility data (optional)
        
        Returns:
            Dictionary of backtest results
        """
        # Validate data
        if price_data.empty:
            raise ValueError("Price data is empty")
        
        # Get date range
        start_date = self.config.start_date or price_data.index[0]
        end_date = self.config.end_date or price_data.index[-1]
        
        # Filter data
        price_data = price_data.loc[start_date:end_date]
        
        if self.config.verbose:
            print(f"Running backtest from {start_date} to {end_date}")
            print(f"Initial capital: ${self.config.initial_capital:,.2f}")
        
        # Set random seed
        np.random.seed(self.config.random_seed)
        
        # Main loop
        for date in price_data.index:
            self._process_day(
                date=date,
                price_row=price_data.loc[date],
                options_data=options_data,
                signals=signals,
                iv_data=iv_data
            )
        
        # Close remaining positions
        self._close_all_positions(
            price_data.index[-1],
            price_data.iloc[-1],
            "Backtest end"
        )
        
        # Calculate results
        results = self._calculate_results()
        
        if self.config.verbose:
            self._print_summary(results)
        
        return results
    
    def _process_day(
        self,
        date: datetime,
        price_row: pd.Series,
        options_data: pd.DataFrame,
        signals: pd.DataFrame = None,
        iv_data: pd.DataFrame = None
    ) -> None:
        """Process a single day in the backtest."""
        # Get current price
        if 'close' in price_row.index:
            current_price = price_row['close']
        elif 'Close' in price_row.index:
            current_price = price_row['Close']
        else:
            current_price = price_row.iloc[0]
        
        # Get today's options data
        if not options_data.empty and 'date' in options_data.columns:
            today_options = options_data[options_data['date'] == date]
        else:
            today_options = pd.DataFrame()
        
        # Get today's signals
        today_signal = None
        if signals is not None and date in signals.index:
            today_signal = signals.loc[date]
        
        # Get current IV
        current_iv = 0.25  # Default
        if iv_data is not None and date in iv_data.index:
            current_iv = iv_data.loc[date].get('atm_iv', 0.25)
        
        # Update existing positions
        self._update_positions(date, current_price, today_options, current_iv)
        
        # Check exit conditions
        self._check_exits(date, current_price, today_options)
        
        # Check entry conditions
        if today_signal is not None:
            self._check_entries(date, current_price, today_options, today_signal, current_iv)
        
        # Update Greeks monitor
        self.greeks_monitor.update(
            timestamp=date,
            delta=self.position_manager.portfolio_delta,
            gamma=self.position_manager.portfolio_gamma,
            theta=self.position_manager.portfolio_theta,
            vega=self.position_manager.portfolio_vega,
            underlying_price=current_price,
            iv=current_iv
        )
        
        # Record daily stats
        self.daily_stats.append({
            'date': date,
            'underlying_price': current_price,
            'portfolio_value': self.position_manager.portfolio_value,
            'capital': self.position_manager.current_capital,
            'unrealized_pnl': self.position_manager.portfolio_value - self.position_manager.current_capital,
            'n_positions': len(self.position_manager.open_positions),
            'delta': self.position_manager.portfolio_delta,
            'gamma': self.position_manager.portfolio_gamma,
            'theta': self.position_manager.portfolio_theta,
            'vega': self.position_manager.portfolio_vega,
            'iv': current_iv
        })
        
        # Record equity
        self.equity_curve.append((date, self.position_manager.portfolio_value))
    
    def _update_positions(
        self,
        date: datetime,
        current_price: float,
        options_data: pd.DataFrame,
        current_iv: float
    ) -> None:
        """Update all open positions with current market data."""
        prices = {}
        greeks = {}
        
        for position in self.position_manager.open_positions:
            for leg in position.legs:
                # Calculate days to expiry
                dte = (leg.expiration - date.date()).days if hasattr(date, 'date') else 0
                dte_years = max(dte, 0) / 365
                
                # Calculate current price and Greeks
                leg_greeks = BlackScholesGreeks.calculate(
                    spot=current_price,
                    strike=leg.strike,
                    time_to_expiry=dte_years,
                    volatility=current_iv,
                    rate=0.05,
                    option_type=leg.option_type.value
                )
                
                key = f"{leg.option_type.value}_{leg.strike}_{leg.expiration}"
                prices[key] = leg_greeks['price']
                greeks[key] = leg_greeks
        
        # Update positions
        self.position_manager.update_positions(date, prices, greeks)
    
    def _check_exits(
        self,
        date: datetime,
        current_price: float,
        options_data: pd.DataFrame
    ) -> None:
        """Check exit conditions for all positions."""
        positions_to_close = []
        
        for position in self.position_manager.open_positions:
            exit_reason = None
            
            # Check DTE exit
            if position.min_dte <= self.config.min_dte_exit:
                exit_reason = "DTE threshold"
            
            # Check profit target
            if position.max_profit != 0:
                profit_pct = position.unrealized_pnl / abs(position.max_profit) * 100
                if profit_pct >= self.config.profit_target_pct:
                    exit_reason = "Profit target"
            
            # Check stop loss
            if position.max_loss != 0:
                loss_pct = position.unrealized_pnl / abs(position.max_loss) * 100
                if loss_pct <= -self.config.stop_loss_pct:
                    exit_reason = "Stop loss"
            
            # Check custom exit conditions
            if position.strategy_name in self.exit_conditions:
                if self.exit_conditions[position.strategy_name](position, current_price):
                    exit_reason = "Custom exit"
            
            if exit_reason:
                positions_to_close.append((position.position_id, exit_reason))
        
        # Close positions
        for position_id, reason in positions_to_close:
            self._close_position(date, position_id, reason, current_price)
    
    def _check_entries(
        self,
        date: datetime,
        current_price: float,
        options_data: pd.DataFrame,
        signal: pd.Series,
        current_iv: float
    ) -> None:
        """Check entry conditions based on signals."""
        # Get signal prediction
        if hasattr(signal, 'get'):
            prediction = signal.get('prediction', signal.get('signal', None))
            confidence = signal.get('confidence', 0.5)
        else:
            prediction = signal
            confidence = 0.5
        
        if prediction is None:
            return
        
        # Map prediction to strategy
        strategy = self._map_signal_to_strategy(prediction, confidence, current_iv)
        
        if strategy is None:
            return
        
        # Check if we can enter
        if len(self.position_manager.open_positions) >= self.config.max_positions:
            return
        
        # Create position based on strategy
        position = self._create_strategy_position(
            strategy=strategy,
            date=date,
            current_price=current_price,
            current_iv=current_iv,
            options_data=options_data
        )
        
        if position:
            self.signals.append({
                'date': date,
                'signal': prediction,
                'strategy': strategy,
                'position_id': position.position_id
            })
    
    def _map_signal_to_strategy(
        self,
        prediction: Any,
        confidence: float,
        current_iv: float
    ) -> Optional[str]:
        """Map model prediction to trading strategy."""
        pred_str = str(prediction).lower()
        
        # High IV environment
        high_iv = current_iv > 0.30
        
        if 'bullish' in pred_str or pred_str == 'long':
            if confidence > 0.7:
                return 'bull_call_spread' if high_iv else 'long_call'
            return 'bull_call_spread'
        
        elif 'bearish' in pred_str or pred_str == 'short':
            if confidence > 0.7:
                return 'bear_put_spread' if high_iv else 'long_put'
            return 'bear_put_spread'
        
        elif 'neutral' in pred_str:
            if high_iv:
                return 'iron_condor'
            return 'iron_butterfly'
        
        elif 'vol_increase' in pred_str or 'buy_vol' in pred_str:
            return 'straddle'
        
        elif 'vol_decrease' in pred_str or 'sell_vol' in pred_str:
            return 'iron_condor'
        
        return None
    
    def _create_strategy_position(
        self,
        strategy: str,
        date: datetime,
        current_price: float,
        current_iv: float,
        options_data: pd.DataFrame
    ) -> Optional[Position]:
        """Create a position for the given strategy."""
        # Default expiration (30 days)
        expiration = (date + timedelta(days=30)).date() if hasattr(date, 'date') else date
        
        # Get ATM strike
        atm_strike = round(current_price / 5) * 5  # Round to nearest 5
        
        # Calculate Greeks
        dte_years = 30 / 365
        
        if strategy == 'long_call':
            legs = self._create_long_call(atm_strike, expiration, current_price, current_iv, dte_years)
        elif strategy == 'long_put':
            legs = self._create_long_put(atm_strike, expiration, current_price, current_iv, dte_years)
        elif strategy == 'bull_call_spread':
            legs = self._create_bull_call_spread(atm_strike, expiration, current_price, current_iv, dte_years)
        elif strategy == 'bear_put_spread':
            legs = self._create_bear_put_spread(atm_strike, expiration, current_price, current_iv, dte_years)
        elif strategy == 'iron_condor':
            legs = self._create_iron_condor(atm_strike, expiration, current_price, current_iv, dte_years)
        elif strategy == 'iron_butterfly':
            legs = self._create_iron_butterfly(atm_strike, expiration, current_price, current_iv, dte_years)
        elif strategy == 'straddle':
            legs = self._create_straddle(atm_strike, expiration, current_price, current_iv, dte_years)
        elif strategy == 'strangle':
            legs = self._create_strangle(atm_strike, expiration, current_price, current_iv, dte_years)
        else:
            return None
        
        if not legs:
            return None
        
        # Execute orders
        if self.config.use_realistic_execution:
            total_slippage = 0
            total_commission = 0
            
            for leg in legs:
                result = self.execution_simulator.execute_order(
                    symbol=leg.symbol,
                    side='buy' if leg.is_long else 'sell',
                    quantity=leg.quantity,
                    price=leg.entry_price,
                    bid=leg.entry_price * 0.98,
                    ask=leg.entry_price * 1.02,
                    timestamp=date,
                    iv=current_iv
                )
                
                if result.success:
                    leg.entry_price = result.fill_price
                    total_slippage += result.slippage
                    total_commission += result.commission
        
        # Open position
        return self.position_manager.open_position(
            symbol='UNDERLYING',
            strategy_name=strategy,
            legs=legs,
            entry_time=date,
            underlying_price=current_price,
            iv=current_iv
        )
    
    def _create_long_call(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create long call position."""
        greeks = BlackScholesGreeks.calculate(price, strike, dte, iv, 0.05, 'call')
        
        return [OptionLeg(
            symbol='UNDERLYING',
            option_type=OptionType.CALL,
            strike=strike,
            expiration=expiration,
            side=PositionSide.LONG,
            quantity=1,
            entry_price=greeks['price'],
            entry_delta=greeks['delta'],
            entry_gamma=greeks['gamma'],
            entry_theta=greeks['theta'],
            entry_vega=greeks['vega'],
            iv_at_entry=iv,
            underlying_at_entry=price
        )]
    
    def _create_long_put(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create long put position."""
        greeks = BlackScholesGreeks.calculate(price, strike, dte, iv, 0.05, 'put')
        
        return [OptionLeg(
            symbol='UNDERLYING',
            option_type=OptionType.PUT,
            strike=strike,
            expiration=expiration,
            side=PositionSide.LONG,
            quantity=1,
            entry_price=greeks['price'],
            entry_delta=greeks['delta'],
            entry_gamma=greeks['gamma'],
            entry_theta=greeks['theta'],
            entry_vega=greeks['vega'],
            iv_at_entry=iv,
            underlying_at_entry=price
        )]
    
    def _create_bull_call_spread(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create bull call spread."""
        long_strike = strike
        short_strike = strike + 5
        
        long_greeks = BlackScholesGreeks.calculate(price, long_strike, dte, iv, 0.05, 'call')
        short_greeks = BlackScholesGreeks.calculate(price, short_strike, dte, iv, 0.05, 'call')
        
        return [
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.CALL, strike=long_strike,
                expiration=expiration, side=PositionSide.LONG, quantity=1,
                entry_price=long_greeks['price'], entry_delta=long_greeks['delta'],
                entry_gamma=long_greeks['gamma'], entry_theta=long_greeks['theta'],
                entry_vega=long_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            ),
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.CALL, strike=short_strike,
                expiration=expiration, side=PositionSide.SHORT, quantity=1,
                entry_price=short_greeks['price'], entry_delta=short_greeks['delta'],
                entry_gamma=short_greeks['gamma'], entry_theta=short_greeks['theta'],
                entry_vega=short_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            )
        ]
    
    def _create_bear_put_spread(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create bear put spread."""
        long_strike = strike
        short_strike = strike - 5
        
        long_greeks = BlackScholesGreeks.calculate(price, long_strike, dte, iv, 0.05, 'put')
        short_greeks = BlackScholesGreeks.calculate(price, short_strike, dte, iv, 0.05, 'put')
        
        return [
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.PUT, strike=long_strike,
                expiration=expiration, side=PositionSide.LONG, quantity=1,
                entry_price=long_greeks['price'], entry_delta=long_greeks['delta'],
                entry_gamma=long_greeks['gamma'], entry_theta=long_greeks['theta'],
                entry_vega=long_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            ),
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.PUT, strike=short_strike,
                expiration=expiration, side=PositionSide.SHORT, quantity=1,
                entry_price=short_greeks['price'], entry_delta=short_greeks['delta'],
                entry_gamma=short_greeks['gamma'], entry_theta=short_greeks['theta'],
                entry_vega=short_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            )
        ]
    
    def _create_iron_condor(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create iron condor."""
        put_long = strike - 10
        put_short = strike - 5
        call_short = strike + 5
        call_long = strike + 10
        
        legs = []
        for s, opt_type, side in [
            (put_long, 'put', PositionSide.LONG),
            (put_short, 'put', PositionSide.SHORT),
            (call_short, 'call', PositionSide.SHORT),
            (call_long, 'call', PositionSide.LONG)
        ]:
            greeks = BlackScholesGreeks.calculate(price, s, dte, iv, 0.05, opt_type)
            legs.append(OptionLeg(
                symbol='UNDERLYING',
                option_type=OptionType.CALL if opt_type == 'call' else OptionType.PUT,
                strike=s, expiration=expiration, side=side, quantity=1,
                entry_price=greeks['price'], entry_delta=greeks['delta'],
                entry_gamma=greeks['gamma'], entry_theta=greeks['theta'],
                entry_vega=greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            ))
        
        return legs
    
    def _create_iron_butterfly(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create iron butterfly."""
        put_long = strike - 5
        call_long = strike + 5
        
        legs = []
        for s, opt_type, side in [
            (put_long, 'put', PositionSide.LONG),
            (strike, 'put', PositionSide.SHORT),
            (strike, 'call', PositionSide.SHORT),
            (call_long, 'call', PositionSide.LONG)
        ]:
            greeks = BlackScholesGreeks.calculate(price, s, dte, iv, 0.05, opt_type)
            legs.append(OptionLeg(
                symbol='UNDERLYING',
                option_type=OptionType.CALL if opt_type == 'call' else OptionType.PUT,
                strike=s, expiration=expiration, side=side, quantity=1,
                entry_price=greeks['price'], entry_delta=greeks['delta'],
                entry_gamma=greeks['gamma'], entry_theta=greeks['theta'],
                entry_vega=greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            ))
        
        return legs
    
    def _create_straddle(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create long straddle."""
        call_greeks = BlackScholesGreeks.calculate(price, strike, dte, iv, 0.05, 'call')
        put_greeks = BlackScholesGreeks.calculate(price, strike, dte, iv, 0.05, 'put')
        
        return [
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.CALL, strike=strike,
                expiration=expiration, side=PositionSide.LONG, quantity=1,
                entry_price=call_greeks['price'], entry_delta=call_greeks['delta'],
                entry_gamma=call_greeks['gamma'], entry_theta=call_greeks['theta'],
                entry_vega=call_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            ),
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.PUT, strike=strike,
                expiration=expiration, side=PositionSide.LONG, quantity=1,
                entry_price=put_greeks['price'], entry_delta=put_greeks['delta'],
                entry_gamma=put_greeks['gamma'], entry_theta=put_greeks['theta'],
                entry_vega=put_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            )
        ]
    
    def _create_strangle(
        self, strike: float, expiration, price: float, iv: float, dte: float
    ) -> List[OptionLeg]:
        """Create long strangle."""
        call_strike = strike + 5
        put_strike = strike - 5
        
        call_greeks = BlackScholesGreeks.calculate(price, call_strike, dte, iv, 0.05, 'call')
        put_greeks = BlackScholesGreeks.calculate(price, put_strike, dte, iv, 0.05, 'put')
        
        return [
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.CALL, strike=call_strike,
                expiration=expiration, side=PositionSide.LONG, quantity=1,
                entry_price=call_greeks['price'], entry_delta=call_greeks['delta'],
                entry_gamma=call_greeks['gamma'], entry_theta=call_greeks['theta'],
                entry_vega=call_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            ),
            OptionLeg(
                symbol='UNDERLYING', option_type=OptionType.PUT, strike=put_strike,
                expiration=expiration, side=PositionSide.LONG, quantity=1,
                entry_price=put_greeks['price'], entry_delta=put_greeks['delta'],
                entry_gamma=put_greeks['gamma'], entry_theta=put_greeks['theta'],
                entry_vega=put_greeks['vega'], iv_at_entry=iv, underlying_at_entry=price
            )
        ]
    
    def _close_position(
        self,
        date: datetime,
        position_id: str,
        reason: str,
        current_price: float
    ) -> None:
        """Close a position and record the trade."""
        position = self.position_manager.positions.get(position_id)
        if not position:
            return
        
        # Get exit prices
        exit_prices = {}
        for leg in position.legs:
            key = f"{leg.option_type.value}_{leg.strike}_{leg.expiration}"
            exit_prices[key] = leg.current_price
        
        # Calculate commission
        total_commission = self.config.commission_per_contract * sum(leg.quantity for leg in position.legs)
        
        # Close position
        pnl = self.position_manager.close_position(
            position_id=position_id,
            exit_time=date,
            exit_reason=reason,
            exit_prices=exit_prices,
            commission=total_commission
        )
        
        # Record trade result
        holding_days = (date - position.entry_time).days if hasattr(date, 'days') else 1
        
        self.trade_results.append(TradeResult(
            trade_id=position_id,
            strategy=position.strategy_name,
            entry_time=position.entry_time,
            exit_time=date,
            pnl=pnl,
            return_pct=pnl / abs(position.total_cost) * 100 if position.total_cost != 0 else 0,
            holding_period=max(holding_days, 1),
            max_drawdown=0,  # Would need to track during position
            max_profit=position.max_profit,
            greeks_at_entry={
                'delta': sum(l.entry_delta for l in position.legs),
                'gamma': sum(l.entry_gamma for l in position.legs),
                'theta': sum(l.entry_theta for l in position.legs),
                'vega': sum(l.entry_vega for l in position.legs)
            }
        ))
    
    def _close_all_positions(
        self,
        date: datetime,
        price_row: pd.Series,
        reason: str
    ) -> None:
        """Close all remaining positions."""
        if 'close' in price_row.index:
            current_price = price_row['close']
        elif 'Close' in price_row.index:
            current_price = price_row['Close']
        else:
            current_price = price_row.iloc[0]
        
        position_ids = [p.position_id for p in self.position_manager.open_positions]
        for position_id in position_ids:
            self._close_position(date, position_id, reason, current_price)
    
    def _calculate_results(self) -> Dict[str, Any]:
        """Calculate final backtest results."""
        # Build equity curve DataFrame
        equity_df = pd.DataFrame(self.equity_curve, columns=['date', 'value'])
        equity_df.set_index('date', inplace=True)
        
        # Calculate performance metrics
        metrics_calc = PerformanceMetrics()
        metrics = metrics_calc.calculate_metrics(
            equity_curve=equity_df['value'],
            trades=self.trade_results
        )
        
        # Greeks summary
        greeks_summary = self.greeks_monitor.get_greeks_summary()
        
        # Execution summary
        execution_summary = self.execution_simulator.get_execution_summary()
        
        return {
            'equity_curve': equity_df,
            'daily_stats': pd.DataFrame(self.daily_stats),
            'trades': self.trade_results,
            'signals': self.signals,
            'metrics': metrics,
            'greeks_summary': greeks_summary,
            'execution_summary': execution_summary,
            'config': self.config.__dict__
        }
    
    def _print_summary(self, results: Dict[str, Any]) -> None:
        """Print backtest summary."""
        metrics = results['metrics']
        
        print("\n" + "=" * 50)
        print("BACKTEST RESULTS")
        print("=" * 50)
        print(f"Total Return: {metrics.get('total_return_pct', 0):.2f}%")
        print(f"Annualized Return: {metrics.get('annualized_return_pct', 0):.2f}%")
        print(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        print(f"Max Drawdown: {metrics.get('max_drawdown_pct', 0):.2f}%")
        print(f"Win Rate: {metrics.get('win_rate_pct', 0):.1f}%")
        print(f"Total Trades: {metrics.get('total_trades', 0)}")
        print(f"Profit Factor: {metrics.get('profit_factor', 0):.2f}")
        print("=" * 50)
    
    def save_results(self, path: str) -> None:
        """Save backtest results to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        results = self._calculate_results()
        
        # Save equity curve
        results['equity_curve'].to_csv(path.parent / 'equity_curve.csv')
        
        # Save daily stats
        results['daily_stats'].to_csv(path.parent / 'daily_stats.csv')
        
        # Save trades
        trades_df = pd.DataFrame([
            {
                'trade_id': t.trade_id,
                'strategy': t.strategy,
                'entry_time': t.entry_time,
                'exit_time': t.exit_time,
                'pnl': t.pnl,
                'return_pct': t.return_pct,
                'holding_period': t.holding_period
            }
            for t in results['trades']
        ])
        trades_df.to_csv(path.parent / 'trades.csv')
        
        print(f"Results saved to {path.parent}")
