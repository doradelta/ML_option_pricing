"""
Performance Metrics

Comprehensive metrics for evaluating options strategy performance.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class TradeResult:
    """Result of a single trade."""
    trade_id: str
    strategy: str
    entry_time: datetime
    exit_time: datetime
    pnl: float
    return_pct: float
    holding_period: int  # Days
    max_drawdown: float
    max_profit: float
    greeks_at_entry: Dict[str, float] = field(default_factory=dict)
    greeks_at_exit: Dict[str, float] = field(default_factory=dict)
    
    @property
    def is_winner(self) -> bool:
        return self.pnl > 0
    
    @property
    def risk_reward_ratio(self) -> float:
        if self.max_drawdown == 0:
            return float('inf') if self.pnl > 0 else 0
        return self.pnl / abs(self.max_drawdown)


class PerformanceMetrics:
    """
    Calculate comprehensive performance metrics for backtests.
    """
    
    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize PerformanceMetrics.
        
        Args:
            risk_free_rate: Annual risk-free rate for Sharpe calculation
        """
        self.risk_free_rate = risk_free_rate
    
    def calculate_metrics(
        self,
        equity_curve: pd.Series,
        trades: List[TradeResult] = None
    ) -> Dict[str, Any]:
        """
        Calculate all performance metrics.
        
        Args:
            equity_curve: Time series of portfolio value
            trades: List of trade results
        
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic returns
        metrics.update(self._calculate_return_metrics(equity_curve))
        
        # Risk metrics
        metrics.update(self._calculate_risk_metrics(equity_curve))
        
        # Drawdown metrics
        metrics.update(self._calculate_drawdown_metrics(equity_curve))
        
        # Risk-adjusted metrics
        metrics.update(self._calculate_risk_adjusted_metrics(equity_curve))
        
        # Trade metrics
        if trades:
            metrics.update(self._calculate_trade_metrics(trades))
        
        return metrics
    
    def _calculate_return_metrics(
        self,
        equity_curve: pd.Series
    ) -> Dict[str, float]:
        """Calculate return-based metrics."""
        if len(equity_curve) < 2:
            return {}
        
        # Total return
        total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100
        
        # Daily returns
        returns = equity_curve.pct_change().dropna()
        
        # Annualized return (assuming 252 trading days)
        n_days = len(returns)
        n_years = n_days / 252
        
        if n_years > 0:
            annualized_return = ((1 + total_return / 100) ** (1 / n_years) - 1) * 100
        else:
            annualized_return = total_return
        
        # Compound annual growth rate
        if n_years > 0 and equity_curve.iloc[0] > 0:
            cagr = ((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / n_years) - 1) * 100
        else:
            cagr = 0
        
        return {
            'total_return_pct': total_return,
            'annualized_return_pct': annualized_return,
            'cagr_pct': cagr,
            'avg_daily_return_pct': returns.mean() * 100,
            'best_day_pct': returns.max() * 100,
            'worst_day_pct': returns.min() * 100,
            'positive_days': (returns > 0).sum(),
            'negative_days': (returns < 0).sum(),
            'pct_positive_days': (returns > 0).mean() * 100
        }
    
    def _calculate_risk_metrics(
        self,
        equity_curve: pd.Series
    ) -> Dict[str, float]:
        """Calculate risk metrics."""
        returns = equity_curve.pct_change().dropna()
        
        if len(returns) < 2:
            return {}
        
        # Volatility
        daily_vol = returns.std()
        annualized_vol = daily_vol * np.sqrt(252)
        
        # Downside deviation (for Sortino)
        downside_returns = returns[returns < 0]
        downside_dev = downside_returns.std() if len(downside_returns) > 0 else 0
        annualized_downside = downside_dev * np.sqrt(252)
        
        # Value at Risk
        var_95 = np.percentile(returns, 5) * 100
        var_99 = np.percentile(returns, 1) * 100
        
        # Conditional VaR (Expected Shortfall)
        cvar_95 = returns[returns <= np.percentile(returns, 5)].mean() * 100
        cvar_99 = returns[returns <= np.percentile(returns, 1)].mean() * 100
        
        # Skewness and Kurtosis
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        return {
            'daily_volatility_pct': daily_vol * 100,
            'annualized_volatility_pct': annualized_vol * 100,
            'downside_deviation_pct': annualized_downside * 100,
            'var_95_pct': var_95,
            'var_99_pct': var_99,
            'cvar_95_pct': cvar_95,
            'cvar_99_pct': cvar_99,
            'skewness': skewness,
            'kurtosis': kurtosis
        }
    
    def _calculate_drawdown_metrics(
        self,
        equity_curve: pd.Series
    ) -> Dict[str, float]:
        """Calculate drawdown metrics."""
        # Running maximum
        running_max = equity_curve.cummax()
        
        # Drawdown series
        drawdowns = (equity_curve - running_max) / running_max
        
        # Maximum drawdown
        max_dd = drawdowns.min() * 100
        
        # Average drawdown
        avg_dd = drawdowns[drawdowns < 0].mean() * 100 if (drawdowns < 0).any() else 0
        
        # Maximum drawdown duration
        in_drawdown = drawdowns < 0
        if in_drawdown.any():
            dd_groups = (~in_drawdown).cumsum()
            dd_durations = in_drawdown.groupby(dd_groups).sum()
            max_dd_duration = dd_durations.max() if len(dd_durations) > 0 else 0
        else:
            max_dd_duration = 0
        
        # Time to recovery
        recovery_time = self._calculate_recovery_time(equity_curve, drawdowns)
        
        # Calmar Ratio (CAGR / Max DD)
        n_years = len(equity_curve) / 252
        if n_years > 0 and max_dd < 0:
            cagr = ((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / n_years) - 1) * 100
            calmar = cagr / abs(max_dd)
        else:
            calmar = 0
        
        return {
            'max_drawdown_pct': max_dd,
            'avg_drawdown_pct': avg_dd,
            'max_drawdown_duration_days': max_dd_duration,
            'recovery_time_days': recovery_time,
            'calmar_ratio': calmar
        }
    
    def _calculate_recovery_time(
        self,
        equity_curve: pd.Series,
        drawdowns: pd.Series
    ) -> int:
        """Calculate time to recover from max drawdown."""
        max_dd_idx = drawdowns.idxmin()
        
        # Find when recovered
        post_dd = equity_curve.loc[max_dd_idx:]
        max_at_dd = equity_curve.cummax().loc[max_dd_idx]
        
        recovered = post_dd >= max_at_dd
        if recovered.any():
            recovery_idx = recovered.idxmax()
            return (recovery_idx - max_dd_idx).days if hasattr(recovery_idx, 'days') else 0
        
        return len(post_dd)  # Still in drawdown
    
    def _calculate_risk_adjusted_metrics(
        self,
        equity_curve: pd.Series
    ) -> Dict[str, float]:
        """Calculate risk-adjusted performance metrics."""
        returns = equity_curve.pct_change().dropna()
        
        if len(returns) < 2:
            return {}
        
        # Annualized values
        ann_return = returns.mean() * 252
        ann_vol = returns.std() * np.sqrt(252)
        
        # Sharpe Ratio
        excess_return = ann_return - self.risk_free_rate
        sharpe = excess_return / ann_vol if ann_vol > 0 else 0
        
        # Sortino Ratio
        downside_returns = returns[returns < 0]
        downside_dev = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino = excess_return / downside_dev if downside_dev > 0 else 0
        
        # Information Ratio (vs 0 benchmark)
        tracking_error = returns.std() * np.sqrt(252)
        ir = ann_return / tracking_error if tracking_error > 0 else 0
        
        # Omega Ratio (threshold = 0)
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        omega = gains / losses if losses > 0 else float('inf')
        
        # Profit Factor
        profit_factor = gains / losses if losses > 0 else float('inf')
        
        # Tail Ratio
        right_tail = np.percentile(returns, 95)
        left_tail = abs(np.percentile(returns, 5))
        tail_ratio = right_tail / left_tail if left_tail > 0 else 1
        
        return {
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'information_ratio': ir,
            'omega_ratio': omega,
            'profit_factor': profit_factor,
            'tail_ratio': tail_ratio
        }
    
    def _calculate_trade_metrics(
        self,
        trades: List[TradeResult]
    ) -> Dict[str, Any]:
        """Calculate trade-level metrics."""
        if not trades:
            return {}
        
        pnls = [t.pnl for t in trades]
        returns = [t.return_pct for t in trades]
        holding_periods = [t.holding_period for t in trades]
        
        winners = [t for t in trades if t.is_winner]
        losers = [t for t in trades if not t.is_winner]
        
        win_rate = len(winners) / len(trades) * 100
        
        # Average win/loss
        avg_win = np.mean([t.pnl for t in winners]) if winners else 0
        avg_loss = np.mean([t.pnl for t in losers]) if losers else 0
        
        # Win/Loss ratio
        win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        
        # Expectancy
        expectancy = (win_rate / 100 * avg_win) + ((100 - win_rate) / 100 * avg_loss)
        
        # Maximum consecutive wins/losses
        max_consec_wins = self._max_consecutive(trades, True)
        max_consec_losses = self._max_consecutive(trades, False)
        
        # Strategy breakdown
        strategy_stats = {}
        for t in trades:
            if t.strategy not in strategy_stats:
                strategy_stats[t.strategy] = {'trades': 0, 'pnl': 0, 'wins': 0}
            strategy_stats[t.strategy]['trades'] += 1
            strategy_stats[t.strategy]['pnl'] += t.pnl
            if t.is_winner:
                strategy_stats[t.strategy]['wins'] += 1
        
        return {
            'total_trades': len(trades),
            'winning_trades': len(winners),
            'losing_trades': len(losers),
            'win_rate_pct': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'win_loss_ratio': win_loss_ratio,
            'expectancy': expectancy,
            'largest_win': max(pnls) if pnls else 0,
            'largest_loss': min(pnls) if pnls else 0,
            'avg_holding_period_days': np.mean(holding_periods),
            'max_consecutive_wins': max_consec_wins,
            'max_consecutive_losses': max_consec_losses,
            'avg_return_per_trade_pct': np.mean(returns),
            'strategy_breakdown': strategy_stats
        }
    
    def _max_consecutive(
        self,
        trades: List[TradeResult],
        winners: bool
    ) -> int:
        """Calculate maximum consecutive wins or losses."""
        max_streak = 0
        current_streak = 0
        
        for trade in trades:
            if trade.is_winner == winners:
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 0
        
        return max_streak


class RiskMetrics:
    """
    Calculate risk-specific metrics for options portfolios.
    """
    
    @staticmethod
    def calculate_portfolio_var(
        equity_curve: pd.Series,
        confidence: float = 0.95,
        horizon_days: int = 1,
        method: str = 'historical'
    ) -> Dict[str, float]:
        """
        Calculate Value at Risk.
        
        Args:
            equity_curve: Portfolio value time series
            confidence: Confidence level
            horizon_days: VaR horizon
            method: 'historical', 'parametric', or 'montecarlo'
        
        Returns:
            VaR metrics
        """
        returns = equity_curve.pct_change().dropna()
        current_value = equity_curve.iloc[-1]
        
        if method == 'historical':
            var_pct = np.percentile(returns, (1 - confidence) * 100)
        
        elif method == 'parametric':
            from scipy.stats import norm
            z = norm.ppf(1 - confidence)
            var_pct = returns.mean() + z * returns.std()
        
        elif method == 'montecarlo':
            n_sims = 10000
            mean = returns.mean()
            std = returns.std()
            simulated = np.random.normal(mean, std, n_sims)
            var_pct = np.percentile(simulated, (1 - confidence) * 100)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Scale to horizon
        var_pct_scaled = var_pct * np.sqrt(horizon_days)
        var_dollar = current_value * var_pct_scaled
        
        # Conditional VaR
        cvar_pct = returns[returns <= np.percentile(returns, (1 - confidence) * 100)].mean()
        cvar_dollar = current_value * cvar_pct * np.sqrt(horizon_days)
        
        return {
            f'var_{int(confidence*100)}': abs(var_dollar),
            f'var_{int(confidence*100)}_pct': abs(var_pct_scaled) * 100,
            f'cvar_{int(confidence*100)}': abs(cvar_dollar),
            f'cvar_{int(confidence*100)}_pct': abs(cvar_pct * np.sqrt(horizon_days)) * 100,
            'horizon_days': horizon_days,
            'method': method
        }
    
    @staticmethod
    def calculate_greeks_risk(
        greeks_history: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Calculate risk metrics from Greeks history.
        
        Args:
            greeks_history: DataFrame with Greeks over time
        
        Returns:
            Greeks risk metrics
        """
        if greeks_history.empty:
            return {}
        
        return {
            'avg_abs_delta': greeks_history['delta'].abs().mean(),
            'max_abs_delta': greeks_history['delta'].abs().max(),
            'delta_volatility': greeks_history['delta'].std(),
            'avg_gamma': greeks_history['gamma'].mean(),
            'gamma_concentration': greeks_history['gamma'].max() / greeks_history['gamma'].mean() if greeks_history['gamma'].mean() > 0 else 0,
            'total_theta_decay': greeks_history['theta'].sum(),
            'avg_daily_theta': greeks_history['theta'].mean(),
            'avg_vega': greeks_history['vega'].mean(),
            'vega_volatility': greeks_history['vega'].std()
        }


class StrategyAnalyzer:
    """
    Analyze and compare different strategy performances.
    """
    
    def __init__(self):
        self.strategies: Dict[str, Dict[str, Any]] = {}
    
    def add_strategy(
        self,
        name: str,
        equity_curve: pd.Series,
        trades: List[TradeResult] = None
    ) -> None:
        """
        Add a strategy for analysis.
        
        Args:
            name: Strategy name
            equity_curve: Equity curve
            trades: Trade results
        """
        metrics_calc = PerformanceMetrics()
        metrics = metrics_calc.calculate_metrics(equity_curve, trades)
        
        self.strategies[name] = {
            'equity_curve': equity_curve,
            'trades': trades,
            'metrics': metrics
        }
    
    def compare_strategies(self) -> pd.DataFrame:
        """
        Compare all strategies.
        
        Returns:
            DataFrame comparing key metrics
        """
        if not self.strategies:
            return pd.DataFrame()
        
        comparison = {}
        key_metrics = [
            'total_return_pct', 'annualized_return_pct', 'sharpe_ratio',
            'sortino_ratio', 'max_drawdown_pct', 'win_rate_pct',
            'profit_factor', 'calmar_ratio'
        ]
        
        for name, data in self.strategies.items():
            comparison[name] = {
                metric: data['metrics'].get(metric, None)
                for metric in key_metrics
            }
        
        return pd.DataFrame(comparison).T
    
    def get_best_strategy(self, metric: str = 'sharpe_ratio') -> str:
        """
        Get the best performing strategy by metric.
        
        Args:
            metric: Metric to compare
        
        Returns:
            Name of best strategy
        """
        if not self.strategies:
            return None
        
        best = max(
            self.strategies.items(),
            key=lambda x: x[1]['metrics'].get(metric, float('-inf'))
        )
        
        return best[0]
    
    def get_correlation_matrix(self) -> pd.DataFrame:
        """
        Calculate correlation between strategy returns.
        
        Returns:
            Correlation matrix
        """
        if len(self.strategies) < 2:
            return pd.DataFrame()
        
        returns = {}
        for name, data in self.strategies.items():
            returns[name] = data['equity_curve'].pct_change()
        
        df = pd.DataFrame(returns)
        return df.corr()
    
    def generate_report(self) -> str:
        """
        Generate a text report comparing strategies.
        
        Returns:
            Report string
        """
        if not self.strategies:
            return "No strategies to analyze."
        
        lines = ["=" * 60]
        lines.append("STRATEGY COMPARISON REPORT")
        lines.append("=" * 60)
        lines.append("")
        
        comparison = self.compare_strategies()
        
        for name in self.strategies:
            lines.append(f"\n{'─' * 40}")
            lines.append(f"Strategy: {name}")
            lines.append(f"{'─' * 40}")
            
            metrics = self.strategies[name]['metrics']
            
            lines.append(f"Total Return: {metrics.get('total_return_pct', 0):.2f}%")
            lines.append(f"Annualized Return: {metrics.get('annualized_return_pct', 0):.2f}%")
            lines.append(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
            lines.append(f"Sortino Ratio: {metrics.get('sortino_ratio', 0):.2f}")
            lines.append(f"Max Drawdown: {metrics.get('max_drawdown_pct', 0):.2f}%")
            lines.append(f"Win Rate: {metrics.get('win_rate_pct', 0):.1f}%")
            lines.append(f"Profit Factor: {metrics.get('profit_factor', 0):.2f}")
            lines.append(f"Total Trades: {metrics.get('total_trades', 0)}")
        
        lines.append(f"\n{'=' * 60}")
        lines.append(f"Best by Sharpe: {self.get_best_strategy('sharpe_ratio')}")
        lines.append(f"Best by Return: {self.get_best_strategy('total_return_pct')}")
        lines.append(f"Best by Drawdown: {self.get_best_strategy('max_drawdown_pct')}")
        lines.append("=" * 60)
        
        return "\n".join(lines)
