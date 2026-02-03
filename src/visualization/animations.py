"""
Strategy Animation Module

Creates animated visualizations for all option strategies, showing:
- Payoff evolution as time passes
- P&L changes with underlying price movement
- Greeks evolution over time
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch, Arrow
from matplotlib.lines import Line2D
from typing import Optional, Dict, List, Tuple, Callable
from pathlib import Path
import warnings

from .payoff_diagrams import (
    StrategyPayoff, 
    StrategyFactory, 
    PayoffDiagram,
    OptionType,
    PositionType
)


class StrategyAnimator:
    """Creates animated visualizations for option strategies."""
    
    # Color scheme
    COLORS = {
        'profit': '#2ecc71',      # Green
        'loss': '#e74c3c',        # Red
        'neutral': '#3498db',     # Blue
        'underlying': '#f39c12',  # Orange
        'grid': '#ecf0f1',        # Light gray
        'text': '#2c3e50',        # Dark gray
        'expiry': '#9b59b6',      # Purple
        'current': '#1abc9c',     # Teal
        'time_lines': [           # Time decay gradient
            '#3498db',  # 30 days
            '#9b59b6',  # 20 days
            '#e74c3c',  # 10 days
            '#c0392b',  # 5 days
            '#000000',  # Expiry
        ]
    }
    
    def __init__(
        self,
        underlying_price: float = 100.0,
        price_range_pct: float = 0.25,
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = 100,
        style: str = 'dark'
    ):
        """
        Initialize StrategyAnimator.
        
        Args:
            underlying_price: Current price of underlying
            price_range_pct: Price range to display as pct of underlying
            figsize: Figure size (width, height)
            dpi: Resolution for saved animations
            style: 'dark' or 'light' theme
        """
        self.underlying_price = underlying_price
        self.price_range_pct = price_range_pct
        self.figsize = figsize
        self.dpi = dpi
        self.style = style
        
        self.factory = StrategyFactory(underlying_price)
        self.payoff_calc = PayoffDiagram(underlying_price, price_range_pct)
        
        self._setup_style()
    
    def _setup_style(self):
        """Configure matplotlib style."""
        if self.style == 'dark':
            plt.style.use('dark_background')
            self.COLORS['grid'] = '#333333'
            self.COLORS['text'] = '#ffffff'
        else:
            plt.style.use('seaborn-v0_8-whitegrid')
    
    def create_static_plot(
        self,
        strategy: StrategyPayoff,
        save_path: Optional[str] = None,
        show_greeks: bool = True,
        show_breakevens: bool = True
    ) -> plt.Figure:
        """
        Create a static payoff diagram with annotations.
        
        Args:
            strategy: StrategyPayoff object
            save_path: Path to save the figure
            show_greeks: Whether to display Greeks
            show_breakevens: Whether to show breakeven points
        
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        spot_prices = self.payoff_calc.spot_prices
        payoff = strategy.total_payoff_at_expiry(spot_prices)
        
        # Fill profit/loss areas
        ax.fill_between(
            spot_prices, payoff, 0,
            where=(payoff >= 0),
            color=self.COLORS['profit'],
            alpha=0.3,
            label='Profit Zone'
        )
        ax.fill_between(
            spot_prices, payoff, 0,
            where=(payoff < 0),
            color=self.COLORS['loss'],
            alpha=0.3,
            label='Loss Zone'
        )
        
        # Plot payoff line
        ax.plot(
            spot_prices, payoff,
            color=self.COLORS['neutral'],
            linewidth=2.5,
            label='P&L at Expiry'
        )
        
        # Add zero line
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.7)
        
        # Add current price line
        ax.axvline(
            x=self.underlying_price,
            color=self.COLORS['underlying'],
            linestyle='--',
            linewidth=1.5,
            label=f'Current Price: ${self.underlying_price:.2f}'
        )
        
        # Add breakeven points
        if show_breakevens:
            breakevens = strategy.breakeven_points(spot_prices)
            for be in breakevens:
                ax.axvline(x=be, color='gray', linestyle=':', linewidth=1.2, alpha=0.8)
                ax.annotate(
                    f'BE: ${be:.2f}',
                    xy=(be, 0),
                    xytext=(be, ax.get_ylim()[1] * 0.1),
                    fontsize=9,
                    ha='center',
                    color=self.COLORS['text']
                )
        
        # Add strike markers
        strikes = set()
        for leg in strategy.option_legs:
            strikes.add(leg.strike)
        
        for strike in strikes:
            ax.axvline(x=strike, color='#95a5a6', linestyle='-.', linewidth=0.8, alpha=0.5)
        
        # Labels and title
        ax.set_xlabel('Underlying Price ($)', fontsize=12, color=self.COLORS['text'])
        ax.set_ylabel('Profit/Loss ($)', fontsize=12, color=self.COLORS['text'])
        ax.set_title(
            f"{strategy.name}\n{strategy.description}",
            fontsize=14,
            fontweight='bold',
            color=self.COLORS['text'],
            pad=20
        )
        
        # Add strategy info box
        max_profit = strategy.max_profit(spot_prices)
        max_loss = strategy.max_loss(spot_prices)
        net_premium = strategy.net_premium()
        
        info_text = f"Max Profit: ${max_profit:,.2f}\n"
        info_text += f"Max Loss: ${max_loss:,.2f}\n"
        info_text += f"Net Premium: ${net_premium:,.2f}"
        
        # Position info box
        props = dict(boxstyle='round,pad=0.5', facecolor='#2c3e50', alpha=0.8)
        ax.text(
            0.02, 0.98, info_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            fontfamily='monospace',
            color='white',
            bbox=props
        )
        
        # Add Greeks if requested
        if show_greeks:
            greeks = self.payoff_calc.strategy_greeks(strategy)
            greeks_text = (
                f"Delta: {greeks['delta']:+.2f}\n"
                f"Gamma: {greeks['gamma']:+.4f}\n"
                f"Theta: {greeks['theta']:+.2f}\n"
                f"Vega: {greeks['vega']:+.2f}"
            )
            ax.text(
                0.98, 0.98, greeks_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment='top',
                horizontalalignment='right',
                fontfamily='monospace',
                color='white',
                bbox=props
            )
        
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"Saved static plot to {save_path}")
        
        return fig
    
    def create_time_decay_animation(
        self,
        strategy: StrategyPayoff,
        save_path: Optional[str] = None,
        days_to_expiry: int = 30,
        fps: int = 10,
        interval: int = 100
    ) -> animation.FuncAnimation:
        """
        Create animation showing P&L evolution as time passes.
        
        Args:
            strategy: StrategyPayoff object
            save_path: Path to save animation (gif or mp4)
            days_to_expiry: Starting days to expiration
            fps: Frames per second for saved animation
            interval: Milliseconds between frames
        
        Returns:
            FuncAnimation object
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        spot_prices = self.payoff_calc.spot_prices
        
        # Calculate payoffs for different times
        time_steps = list(range(days_to_expiry, -1, -1))
        all_payoffs = []
        
        for days in time_steps:
            if days == 0:
                payoff = strategy.total_payoff_at_expiry(spot_prices)
            else:
                payoff = strategy.total_payoff_before_expiry(spot_prices, days)
            all_payoffs.append(payoff)
        
        # Find global y limits
        all_payoffs_arr = np.array(all_payoffs)
        y_min = np.min(all_payoffs_arr) * 1.1
        y_max = np.max(all_payoffs_arr) * 1.1
        
        # Initialize plot elements
        line, = ax.plot([], [], lw=2.5, color=self.COLORS['neutral'])
        fill_profit = ax.fill_between([], [], 0, color=self.COLORS['profit'], alpha=0.3)
        fill_loss = ax.fill_between([], [], 0, color=self.COLORS['loss'], alpha=0.3)
        
        time_text = ax.text(
            0.02, 0.95, '',
            transform=ax.transAxes,
            fontsize=14,
            fontweight='bold',
            color=self.COLORS['text'],
            bbox=dict(boxstyle='round', facecolor='#2c3e50', alpha=0.8)
        )
        
        # Static elements
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.7)
        ax.axvline(
            x=self.underlying_price,
            color=self.COLORS['underlying'],
            linestyle='--',
            linewidth=1.5
        )
        
        # Plot expiry payoff as reference (faded)
        expiry_payoff = strategy.total_payoff_at_expiry(spot_prices)
        ax.plot(
            spot_prices, expiry_payoff,
            color=self.COLORS['expiry'],
            linewidth=1.5,
            linestyle=':',
            alpha=0.5,
            label='At Expiry'
        )
        
        ax.set_xlim(spot_prices[0], spot_prices[-1])
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel('Underlying Price ($)', fontsize=12)
        ax.set_ylabel('Profit/Loss ($)', fontsize=12)
        ax.set_title(f"{strategy.name} - Time Decay Animation", fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')
        
        def init():
            line.set_data([], [])
            time_text.set_text('')
            return line, time_text
        
        def animate(frame):
            days = time_steps[frame]
            payoff = all_payoffs[frame]
            
            line.set_data(spot_prices, payoff)
            
            # Update color based on time remaining
            progress = frame / len(time_steps)
            color_idx = min(int(progress * len(self.COLORS['time_lines'])), 
                           len(self.COLORS['time_lines']) - 1)
            line.set_color(self.COLORS['time_lines'][color_idx])
            
            if days == 0:
                time_text.set_text(f'📅 EXPIRATION DAY')
            else:
                time_text.set_text(f'📅 Days to Expiry: {days}')
            
            # Update fills
            ax.collections.clear()  # Remove old fills
            ax.fill_between(
                spot_prices, payoff, 0,
                where=(payoff >= 0),
                color=self.COLORS['profit'],
                alpha=0.3
            )
            ax.fill_between(
                spot_prices, payoff, 0,
                where=(payoff < 0),
                color=self.COLORS['loss'],
                alpha=0.3
            )
            
            return line, time_text
        
        anim = animation.FuncAnimation(
            fig, animate, init_func=init,
            frames=len(time_steps),
            interval=interval,
            blit=False,
            repeat=True
        )
        
        if save_path:
            self._save_animation(anim, save_path, fps)
        
        return anim
    
    def create_price_movement_animation(
        self,
        strategy: StrategyPayoff,
        save_path: Optional[str] = None,
        price_path: Optional[np.ndarray] = None,
        fps: int = 15,
        interval: int = 67
    ) -> animation.FuncAnimation:
        """
        Create animation showing P&L as underlying price moves.
        
        Args:
            strategy: StrategyPayoff object
            save_path: Path to save animation
            price_path: Custom price path (if None, random walk is generated)
            fps: Frames per second
            interval: Milliseconds between frames
        
        Returns:
            FuncAnimation object
        """
        fig, (ax1, ax2) = plt.subplots(
            2, 1, 
            figsize=(self.figsize[0], self.figsize[1] + 4),
            gridspec_kw={'height_ratios': [2, 1]},
            dpi=self.dpi
        )
        
        spot_prices = self.payoff_calc.spot_prices
        expiry_payoff = strategy.total_payoff_at_expiry(spot_prices)
        
        # Generate price path if not provided
        if price_path is None:
            n_frames = 150
            np.random.seed(42)
            returns = np.random.normal(0, 0.01, n_frames)
            price_path = self.underlying_price * np.exp(np.cumsum(returns))
        
        n_frames = len(price_path)
        
        # Upper plot: Payoff diagram
        ax1.plot(
            spot_prices, expiry_payoff,
            color=self.COLORS['neutral'],
            linewidth=2.5,
            label='P&L at Expiry'
        )
        ax1.fill_between(
            spot_prices, expiry_payoff, 0,
            where=(expiry_payoff >= 0),
            color=self.COLORS['profit'],
            alpha=0.3
        )
        ax1.fill_between(
            spot_prices, expiry_payoff, 0,
            where=(expiry_payoff < 0),
            color=self.COLORS['loss'],
            alpha=0.3
        )
        ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        
        # Moving price indicator
        price_marker, = ax1.plot([], [], 'o', markersize=15, color=self.COLORS['underlying'])
        price_line = ax1.axvline(x=self.underlying_price, color=self.COLORS['underlying'], 
                                  linestyle='--', linewidth=1.5, alpha=0.7)
        
        # P&L indicator
        pnl_text = ax1.text(
            0.02, 0.95, '',
            transform=ax1.transAxes,
            fontsize=14,
            fontweight='bold',
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='#2c3e50', alpha=0.8)
        )
        
        ax1.set_xlim(spot_prices[0], spot_prices[-1])
        ax1.set_ylim(min(expiry_payoff) * 1.2, max(expiry_payoff) * 1.2)
        ax1.set_xlabel('Underlying Price ($)', fontsize=12)
        ax1.set_ylabel('Profit/Loss ($)', fontsize=12)
        ax1.set_title(f"{strategy.name} - Price Movement", fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='lower right')
        
        # Lower plot: Price chart
        price_line_chart, = ax2.plot([], [], color=self.COLORS['underlying'], linewidth=2)
        ax2.axhline(y=self.underlying_price, color='gray', linestyle=':', alpha=0.5)
        
        ax2.set_xlim(0, n_frames)
        ax2.set_ylim(min(price_path) * 0.98, max(price_path) * 1.02)
        ax2.set_xlabel('Time', fontsize=12)
        ax2.set_ylabel('Underlying Price ($)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        def init():
            price_marker.set_data([], [])
            price_line_chart.set_data([], [])
            pnl_text.set_text('')
            return price_marker, price_line_chart, pnl_text
        
        def animate(frame):
            current_price = price_path[frame]
            
            # Find P&L at current price
            idx = np.argmin(np.abs(spot_prices - current_price))
            current_pnl = expiry_payoff[idx]
            
            # Update price marker on payoff diagram
            price_marker.set_data([current_price], [current_pnl])
            price_line.set_xdata([current_price, current_price])
            
            # Update P&L text
            pnl_color = self.COLORS['profit'] if current_pnl >= 0 else self.COLORS['loss']
            pnl_text.set_text(f'Price: ${current_price:.2f}\nP&L: ${current_pnl:+,.2f}')
            pnl_text.set_color(pnl_color)
            
            # Update price chart
            price_line_chart.set_data(range(frame + 1), price_path[:frame + 1])
            
            return price_marker, price_line_chart, pnl_text
        
        anim = animation.FuncAnimation(
            fig, animate, init_func=init,
            frames=n_frames,
            interval=interval,
            blit=False,
            repeat=True
        )
        
        if save_path:
            self._save_animation(anim, save_path, fps)
        
        return anim
    
    def create_greeks_animation(
        self,
        strategy: StrategyPayoff,
        save_path: Optional[str] = None,
        days_to_expiry: int = 30,
        fps: int = 10,
        interval: int = 100
    ) -> animation.FuncAnimation:
        """
        Create animation showing Greeks evolution over time.
        
        Args:
            strategy: StrategyPayoff object
            save_path: Path to save animation
            days_to_expiry: Starting days to expiration
            fps: Frames per second
            interval: Milliseconds between frames
        
        Returns:
            FuncAnimation object
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        ax_delta, ax_gamma, ax_theta, ax_vega = axes.flatten()
        
        spot_prices = self.payoff_calc.spot_prices
        time_steps = list(range(days_to_expiry, 0, -1))  # Don't include 0 (causes issues)
        
        # Calculate Greeks across all prices for each time step
        all_greeks = {greek: [] for greek in ['delta', 'gamma', 'theta', 'vega']}
        
        for days in time_steps:
            greeks_at_prices = {greek: [] for greek in all_greeks}
            
            for price in spot_prices[::5]:  # Sample every 5th price for speed
                # Temporarily modify underlying price
                self.payoff_calc.underlying_price = price
                greeks = self.payoff_calc.strategy_greeks(strategy, days_remaining=days)
                
                for greek in all_greeks:
                    greeks_at_prices[greek].append(greeks[greek])
            
            for greek in all_greeks:
                all_greeks[greek].append(greeks_at_prices[greek])
        
        # Reset underlying price
        self.payoff_calc.underlying_price = self.underlying_price
        
        sampled_prices = spot_prices[::5]
        
        # Find global limits for each Greek
        limits = {}
        for greek, values in all_greeks.items():
            all_vals = np.array(values).flatten()
            limits[greek] = (np.min(all_vals) * 1.1, np.max(all_vals) * 1.1)
        
        # Initialize lines
        lines = {}
        greek_axes = {'delta': ax_delta, 'gamma': ax_gamma, 'theta': ax_theta, 'vega': ax_vega}
        greek_colors = {'delta': '#3498db', 'gamma': '#e74c3c', 'theta': '#2ecc71', 'vega': '#9b59b6'}
        
        for greek, ax in greek_axes.items():
            lines[greek], = ax.plot([], [], lw=2.5, color=greek_colors[greek])
            ax.set_xlim(sampled_prices[0], sampled_prices[-1])
            ax.set_ylim(*limits[greek])
            ax.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
            ax.axvline(x=self.underlying_price, color=self.COLORS['underlying'], 
                      linestyle='--', alpha=0.7)
            ax.set_xlabel('Underlying Price ($)')
            ax.set_ylabel(greek.capitalize())
            ax.set_title(greek.capitalize(), fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        time_text = fig.text(
            0.5, 0.98, '',
            fontsize=14,
            fontweight='bold',
            ha='center',
            va='top',
            transform=fig.transFigure
        )
        
        fig.suptitle(f"{strategy.name} - Greeks Evolution", fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        def init():
            for greek in lines:
                lines[greek].set_data([], [])
            time_text.set_text('')
            return list(lines.values()) + [time_text]
        
        def animate(frame):
            days = time_steps[frame]
            
            for greek in lines:
                lines[greek].set_data(sampled_prices, all_greeks[greek][frame])
            
            time_text.set_text(f'Days to Expiry: {days}')
            
            return list(lines.values()) + [time_text]
        
        anim = animation.FuncAnimation(
            fig, animate, init_func=init,
            frames=len(time_steps),
            interval=interval,
            blit=False,
            repeat=True
        )
        
        if save_path:
            self._save_animation(anim, save_path, fps)
        
        return anim
    
    def create_strategy_comparison_animation(
        self,
        strategies: List[StrategyPayoff],
        save_path: Optional[str] = None,
        fps: int = 2,
        interval: int = 1500
    ) -> animation.FuncAnimation:
        """
        Create animation comparing multiple strategies.
        
        Args:
            strategies: List of StrategyPayoff objects to compare
            save_path: Path to save animation
            fps: Frames per second
            interval: Milliseconds between frames
        
        Returns:
            FuncAnimation object
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        spot_prices = self.payoff_calc.spot_prices
        
        # Pre-calculate all payoffs
        payoffs = [s.total_payoff_at_expiry(spot_prices) for s in strategies]
        
        # Find global limits
        all_payoffs_arr = np.array(payoffs)
        y_min = np.min(all_payoffs_arr) * 1.1
        y_max = np.max(all_payoffs_arr) * 1.1
        
        # Initialize plot
        line, = ax.plot([], [], lw=2.5, color=self.COLORS['neutral'])
        
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
        ax.axvline(x=self.underlying_price, color=self.COLORS['underlying'], 
                  linestyle='--', linewidth=1.5)
        
        ax.set_xlim(spot_prices[0], spot_prices[-1])
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel('Underlying Price ($)', fontsize=12)
        ax.set_ylabel('Profit/Loss ($)', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        title_text = ax.set_title('', fontsize=14, fontweight='bold')
        
        info_text = ax.text(
            0.02, 0.95, '',
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#2c3e50', alpha=0.8),
            color='white'
        )
        
        def init():
            line.set_data([], [])
            return line, title_text, info_text
        
        def animate(frame):
            strategy = strategies[frame]
            payoff = payoffs[frame]
            
            line.set_data(spot_prices, payoff)
            
            # Clear and refill
            ax.collections.clear()
            ax.fill_between(
                spot_prices, payoff, 0,
                where=(payoff >= 0),
                color=self.COLORS['profit'],
                alpha=0.3
            )
            ax.fill_between(
                spot_prices, payoff, 0,
                where=(payoff < 0),
                color=self.COLORS['loss'],
                alpha=0.3
            )
            
            title_text.set_text(f"{strategy.name}")
            
            max_profit = strategy.max_profit(spot_prices)
            max_loss = strategy.max_loss(spot_prices)
            net_premium = strategy.net_premium()
            
            info_text.set_text(
                f"{strategy.description}\n\n"
                f"Max Profit: ${max_profit:,.2f}\n"
                f"Max Loss: ${max_loss:,.2f}\n"
                f"Net Premium: ${net_premium:,.2f}"
            )
            
            return line, title_text, info_text
        
        anim = animation.FuncAnimation(
            fig, animate, init_func=init,
            frames=len(strategies),
            interval=interval,
            blit=False,
            repeat=True
        )
        
        if save_path:
            self._save_animation(anim, save_path, fps)
        
        return anim
    
    def _save_animation(
        self, 
        anim: animation.FuncAnimation, 
        save_path: str, 
        fps: int
    ):
        """Save animation to file."""
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if save_path.endswith('.gif'):
            writer = animation.PillowWriter(fps=fps)
        elif save_path.endswith('.mp4'):
            writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
        else:
            writer = animation.PillowWriter(fps=fps)
            save_path = str(path.with_suffix('.gif'))
        
        try:
            anim.save(save_path, writer=writer)
            print(f"✓ Saved animation to {save_path}")
        except Exception as e:
            warnings.warn(f"Could not save animation: {e}")
    
    def create_all_static_plots(
        self,
        output_dir: str = "images/strategies"
    ) -> Dict[str, str]:
        """
        Create static plots for all strategies.
        
        Args:
            output_dir: Directory to save plots
        
        Returns:
            Dictionary mapping strategy names to file paths
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        strategies = self.factory.get_all_strategies()
        saved_paths = {}
        
        for name, strategy in strategies.items():
            filename = f"{name}.png"
            filepath = output_path / filename
            
            try:
                fig = self.create_static_plot(strategy, str(filepath))
                plt.close(fig)
                saved_paths[name] = str(filepath)
                print(f"✓ Created {name}")
            except Exception as e:
                warnings.warn(f"Could not create {name}: {e}")
        
        return saved_paths


def create_all_strategy_animations(
    output_dir: str = "animations",
    underlying_price: float = 100.0,
    animation_type: str = "time_decay"
) -> Dict[str, str]:
    """
    Create animations for all strategies.
    
    Args:
        output_dir: Directory to save animations
        underlying_price: Starting underlying price
        animation_type: Type of animation ('time_decay', 'price_movement', 'greeks')
    
    Returns:
        Dictionary mapping strategy names to file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    animator = StrategyAnimator(underlying_price=underlying_price)
    strategies = animator.factory.get_all_strategies()
    saved_paths = {}
    
    for name, strategy in strategies.items():
        filename = f"{name}_{animation_type}.gif"
        filepath = output_path / filename
        
        try:
            if animation_type == "time_decay":
                anim = animator.create_time_decay_animation(
                    strategy, 
                    save_path=str(filepath)
                )
            elif animation_type == "price_movement":
                anim = animator.create_price_movement_animation(
                    strategy,
                    save_path=str(filepath)
                )
            elif animation_type == "greeks":
                anim = animator.create_greeks_animation(
                    strategy,
                    save_path=str(filepath)
                )
            
            plt.close('all')
            saved_paths[name] = str(filepath)
            
        except Exception as e:
            warnings.warn(f"Could not create animation for {name}: {e}")
    
    return saved_paths


if __name__ == "__main__":
    # Demo: Create all static plots and a sample animation
    animator = StrategyAnimator(underlying_price=100.0)
    
    # Create static plots for all strategies
    print("Creating static plots for all strategies...")
    animator.create_all_static_plots("../../../images/strategies")
    
    # Create sample time decay animation
    print("\nCreating sample time decay animation...")
    iron_condor = animator.factory.iron_condor()
    animator.create_time_decay_animation(
        iron_condor,
        save_path="../../../animations/iron_condor_time_decay.gif"
    )
    
    print("\nDone!")
