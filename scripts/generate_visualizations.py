#!/usr/bin/env python3
"""
Generate Strategy Visualizations

This script generates static images and animated GIFs for all
options strategies covered in Natenberg's "Option Volatility and Pricing".

Run: python scripts/generate_visualizations.py
Output: images/ directory with PNG and GIF files
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm

# Create output directory
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'images')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Styling
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'profit': '#2ecc71',
    'loss': '#e74c3c',
    'neutral': '#3498db',
    'call': '#27ae60',
    'put': '#e74c3c',
    'spread': '#9b59b6',
    'background': '#f8f9fa'
}


def black_scholes(S, K, T, r, sigma, option_type='call'):
    """Calculate Black-Scholes option price."""
    if T <= 0:
        if option_type == 'call':
            return np.maximum(0, S - K)
        else:
            return np.maximum(0, K - S)
    
    d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    
    return price


def save_figure(fig, name, dpi=150):
    """Save figure to output directory."""
    filepath = os.path.join(OUTPUT_DIR, f"{name}.png")
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"  ✓ Saved: {filepath}")
    plt.close(fig)


def generate_basic_options():
    """Generate basic options payoff diagrams."""
    print("\n📊 Generating basic options payoffs...")
    
    S = np.linspace(70, 130, 200)
    K = 100
    premium_call = 5
    premium_put = 5
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    strategies = [
        ('Long Call', np.maximum(0, S - K) - premium_call, COLORS['call']),
        ('Long Put', np.maximum(0, K - S) - premium_put, COLORS['put']),
        ('Short Call', premium_call - np.maximum(0, S - K), '#c0392b'),
        ('Short Put', premium_put - np.maximum(0, K - S), '#d35400')
    ]
    
    for ax, (title, payoff, color) in zip(axes.flat, strategies):
        ax.plot(S, payoff, color=color, linewidth=3, label=title)
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
        ax.axvline(x=K, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        ax.fill_between(S, payoff, 0, where=payoff > 0, alpha=0.3, color=COLORS['profit'])
        ax.fill_between(S, payoff, 0, where=payoff < 0, alpha=0.3, color=COLORS['loss'])
        ax.set_xlabel('Stock Price at Expiration ($)', fontsize=11)
        ax.set_ylabel('Profit/Loss ($)', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(70, 130)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Basic Options Payoff Diagrams', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'basic_options_payoffs')


def generate_vertical_spreads():
    """Generate vertical spread payoff diagrams."""
    print("\n📊 Generating vertical spreads...")
    
    S = np.linspace(70, 130, 200)
    K1, K2 = 95, 105
    
    # Bull Call Spread
    premium_low = 8
    premium_high = 3
    net_debit = premium_low - premium_high
    bull_call = np.maximum(0, S - K1) - np.maximum(0, S - K2) - net_debit
    
    # Bear Put Spread
    premium_put_high = 8
    premium_put_low = 3
    net_debit_put = premium_put_high - premium_put_low
    bear_put = np.maximum(0, K2 - S) - np.maximum(0, K1 - S) - net_debit_put
    
    # Bull Put Spread (credit)
    credit = premium_put_high - premium_put_low
    bull_put = credit - np.maximum(0, K2 - S) + np.maximum(0, K1 - S)
    
    # Bear Call Spread (credit)
    credit_call = premium_low - premium_high
    bear_call = credit_call - np.maximum(0, S - K1) + np.maximum(0, S - K2)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    spreads = [
        ('Bull Call Spread (Debit)', bull_call, COLORS['profit']),
        ('Bear Put Spread (Debit)', bear_put, COLORS['loss']),
        ('Bull Put Spread (Credit)', bull_put, '#16a085'),
        ('Bear Call Spread (Credit)', bear_call, '#c0392b')
    ]
    
    for ax, (title, payoff, color) in zip(axes.flat, spreads):
        ax.plot(S, payoff, color=color, linewidth=3)
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
        ax.axvline(x=K1, color='blue', linestyle='--', linewidth=1, alpha=0.5, label=f'${K1}')
        ax.axvline(x=K2, color='red', linestyle='--', linewidth=1, alpha=0.5, label=f'${K2}')
        ax.fill_between(S, payoff, 0, where=payoff > 0, alpha=0.3, color=COLORS['profit'])
        ax.fill_between(S, payoff, 0, where=payoff < 0, alpha=0.3, color=COLORS['loss'])
        ax.set_xlabel('Stock Price at Expiration ($)', fontsize=11)
        ax.set_ylabel('Profit/Loss ($)', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(70, 130)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Vertical Spreads', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'vertical_spreads')


def generate_straddle_strangle():
    """Generate straddle and strangle payoffs."""
    print("\n📊 Generating straddle and strangle...")
    
    S = np.linspace(60, 140, 200)
    K = 100
    K_put, K_call = 95, 105
    
    # Long Straddle
    call_prem = 5
    put_prem = 5
    long_straddle = np.maximum(0, S - K) + np.maximum(0, K - S) - (call_prem + put_prem)
    
    # Short Straddle
    short_straddle = (call_prem + put_prem) - np.maximum(0, S - K) - np.maximum(0, K - S)
    
    # Long Strangle
    strangle_call_prem = 3
    strangle_put_prem = 3
    long_strangle = np.maximum(0, S - K_call) + np.maximum(0, K_put - S) - (strangle_call_prem + strangle_put_prem)
    
    # Short Strangle
    short_strangle = (strangle_call_prem + strangle_put_prem) - np.maximum(0, S - K_call) - np.maximum(0, K_put - S)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    strategies = [
        ('Long Straddle', long_straddle, '#9b59b6', [K]),
        ('Short Straddle', short_straddle, '#e67e22', [K]),
        ('Long Strangle', long_strangle, '#3498db', [K_put, K_call]),
        ('Short Strangle', short_strangle, '#e74c3c', [K_put, K_call])
    ]
    
    for ax, (title, payoff, color, strikes) in zip(axes.flat, strategies):
        ax.plot(S, payoff, color=color, linewidth=3)
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
        for k in strikes:
            ax.axvline(x=k, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        ax.fill_between(S, payoff, 0, where=payoff > 0, alpha=0.3, color=COLORS['profit'])
        ax.fill_between(S, payoff, 0, where=payoff < 0, alpha=0.3, color=COLORS['loss'])
        ax.set_xlabel('Stock Price at Expiration ($)', fontsize=11)
        ax.set_ylabel('Profit/Loss ($)', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(60, 140)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Straddles and Strangles', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'straddle_strangle')


def generate_butterfly():
    """Generate butterfly spread payoffs."""
    print("\n📊 Generating butterfly spreads...")
    
    S = np.linspace(70, 130, 200)
    K1, K2, K3 = 90, 100, 110
    
    # Long Call Butterfly
    net_debit = 3
    long_butterfly = (
        np.maximum(0, S - K1) -
        2 * np.maximum(0, S - K2) +
        np.maximum(0, S - K3) -
        net_debit
    )
    
    # Short Call Butterfly
    short_butterfly = -long_butterfly
    
    # Iron Butterfly
    iron_credit = 8
    iron_butterfly = (
        iron_credit -
        np.maximum(0, S - K2) -
        np.maximum(0, K2 - S) +
        np.maximum(0, K1 - S) +
        np.maximum(0, S - K3)
    )
    
    # Broken Wing Butterfly
    K1_bw, K2_bw, K3_bw = 90, 100, 115
    bw_butterfly = (
        np.maximum(0, S - K1_bw) -
        2 * np.maximum(0, S - K2_bw) +
        np.maximum(0, S - K3_bw) - 2
    )
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    strategies = [
        ('Long Butterfly', long_butterfly, '#9b59b6', [K1, K2, K3]),
        ('Short Butterfly', short_butterfly, '#e67e22', [K1, K2, K3]),
        ('Iron Butterfly', iron_butterfly, '#16a085', [K1, K2, K3]),
        ('Broken Wing Butterfly', bw_butterfly, '#3498db', [K1_bw, K2_bw, K3_bw])
    ]
    
    for ax, (title, payoff, color, strikes) in zip(axes.flat, strategies):
        ax.plot(S, payoff, color=color, linewidth=3)
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
        for k in strikes:
            ax.axvline(x=k, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.fill_between(S, payoff, 0, where=payoff > 0, alpha=0.3, color=COLORS['profit'])
        ax.fill_between(S, payoff, 0, where=payoff < 0, alpha=0.3, color=COLORS['loss'])
        ax.set_xlabel('Stock Price at Expiration ($)', fontsize=11)
        ax.set_ylabel('Profit/Loss ($)', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(70, 130)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Butterfly Spreads', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'butterfly_spreads')


def generate_iron_condor():
    """Generate iron condor payoff."""
    print("\n📊 Generating iron condor...")
    
    S = np.linspace(60, 140, 200)
    K1, K2, K3, K4 = 80, 90, 110, 120
    credit = 5
    
    iron_condor = (
        credit +
        np.maximum(0, K1 - S) -
        np.maximum(0, K2 - S) -
        np.maximum(0, S - K3) +
        np.maximum(0, S - K4)
    )
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(S, iron_condor, color='#9b59b6', linewidth=3, label='Iron Condor')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
    
    for k, label in zip([K1, K2, K3, K4], ['Long Put', 'Short Put', 'Short Call', 'Long Call']):
        ax.axvline(x=k, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    
    ax.fill_between(S, iron_condor, 0, where=iron_condor > 0, alpha=0.3, color=COLORS['profit'])
    ax.fill_between(S, iron_condor, 0, where=iron_condor < 0, alpha=0.3, color=COLORS['loss'])
    
    # Annotations
    ax.annotate(f'Max Profit: ${credit}', xy=(100, credit + 0.5), ha='center', fontsize=12, fontweight='bold')
    ax.annotate(f'Max Loss: ${K2-K1-credit}', xy=(75, -(K2-K1-credit)-0.5), ha='center', fontsize=12)
    
    ax.set_xlabel('Stock Price at Expiration ($)', fontsize=12)
    ax.set_ylabel('Profit/Loss ($)', fontsize=12)
    ax.set_title('Iron Condor', fontsize=16, fontweight='bold')
    ax.set_xlim(60, 140)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=11)
    
    plt.tight_layout()
    save_figure(fig, 'iron_condor')


def generate_calendar_spread():
    """Generate calendar spread visualization."""
    print("\n📊 Generating calendar spreads...")
    
    S = np.linspace(80, 120, 200)
    K = 100
    r = 0.05
    sigma = 0.20
    
    # Short front month, long back month
    T_front = 14/365
    T_back = 45/365
    
    # Calculate values at different points in time
    times_remaining = [14, 7, 3, 0]  # days until front expiration
    
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(times_remaining)))
    
    for days, color in zip(times_remaining, colors):
        T_f = days / 365
        T_b = T_f + (T_back - T_front)  # back month always has same time difference
        
        front_value = np.array([black_scholes(s, K, T_f, r, sigma, 'call') for s in S])
        back_value = np.array([black_scholes(s, K, T_b, r, sigma, 'call') for s in S])
        
        calendar_value = back_value - front_value - 2  # Subtract initial debit
        
        ax.plot(S, calendar_value, color=color, linewidth=2.5, label=f'{days} DTE (front)')
    
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
    ax.axvline(x=K, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    
    ax.set_xlabel('Stock Price ($)', fontsize=12)
    ax.set_ylabel('Position Value ($)', fontsize=12)
    ax.set_title('Calendar Spread Value Over Time', fontsize=16, fontweight='bold')
    ax.legend(title='Days to Front Expiration', loc='best')
    ax.set_xlim(80, 120)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, 'calendar_spread')


def generate_ratio_spreads():
    """Generate ratio spread payoffs."""
    print("\n📊 Generating ratio spreads...")
    
    S = np.linspace(70, 150, 200)
    K1, K2 = 100, 110
    
    # Ratio Call Spread (1x2): Buy 1 ATM call, sell 2 OTM calls
    premium_buy = 6
    premium_sell = 3
    net = premium_buy - 2 * premium_sell
    
    ratio_call = np.maximum(0, S - K1) - 2 * np.maximum(0, S - K2) - net
    
    # Ratio Put Spread (1x2): Buy 1 ATM put, sell 2 OTM puts
    K_put_buy, K_put_sell = 100, 90
    ratio_put = np.maximum(0, K_put_buy - S) - 2 * np.maximum(0, K_put_sell - S) - net
    
    # Back Spread Call (2x1): Sell 1 ATM, buy 2 OTM
    backspread_call = -np.maximum(0, S - K1) + 2 * np.maximum(0, S - K2) + net
    
    # Back Spread Put
    backspread_put = -np.maximum(0, K_put_buy - S) + 2 * np.maximum(0, K_put_sell - S) + net
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    strategies = [
        ('Ratio Call Spread (1x2)', ratio_call, '#e74c3c'),
        ('Ratio Put Spread (1x2)', ratio_put, '#3498db'),
        ('Call Backspread (2x1)', backspread_call, '#27ae60'),
        ('Put Backspread (2x1)', backspread_put, '#9b59b6')
    ]
    
    for ax, (title, payoff, color) in zip(axes.flat, strategies):
        ax.plot(S, payoff, color=color, linewidth=3)
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
        ax.fill_between(S, payoff, 0, where=payoff > 0, alpha=0.3, color=COLORS['profit'])
        ax.fill_between(S, payoff, 0, where=payoff < 0, alpha=0.3, color=COLORS['loss'])
        ax.set_xlabel('Stock Price at Expiration ($)', fontsize=11)
        ax.set_ylabel('Profit/Loss ($)', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(70, 150)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Ratio Spreads', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'ratio_spreads')


def generate_greeks_chart():
    """Generate Greeks visualization."""
    print("\n📊 Generating Greeks profiles...")
    
    S = np.linspace(70, 130, 200)
    K = 100
    T = 30/365
    r = 0.05
    sigma = 0.20
    
    # Calculate Greeks
    d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    delta_call = norm.cdf(d1)
    delta_put = norm.cdf(d1) - 1
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    theta_call = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r*T) * norm.cdf(d2)) / 365
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Delta
    axes[0, 0].plot(S, delta_call, color=COLORS['call'], linewidth=2.5, label='Call Delta')
    axes[0, 0].plot(S, delta_put, color=COLORS['put'], linewidth=2.5, label='Put Delta')
    axes[0, 0].axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    axes[0, 0].axhline(y=0.5, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    axes[0, 0].axhline(y=-0.5, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    axes[0, 0].axvline(x=K, color='gray', linestyle='--', linewidth=0.5)
    axes[0, 0].set_xlabel('Stock Price ($)')
    axes[0, 0].set_ylabel('Delta')
    axes[0, 0].set_title('Delta (Directional Exposure)', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].set_ylim(-1.1, 1.1)
    
    # Gamma
    axes[0, 1].plot(S, gamma, color='#9b59b6', linewidth=2.5)
    axes[0, 1].fill_between(S, gamma, alpha=0.3, color='#9b59b6')
    axes[0, 1].axvline(x=K, color='gray', linestyle='--', linewidth=0.5)
    axes[0, 1].set_xlabel('Stock Price ($)')
    axes[0, 1].set_ylabel('Gamma')
    axes[0, 1].set_title('Gamma (Delta Sensitivity)', fontsize=12, fontweight='bold')
    
    # Theta
    axes[1, 0].plot(S, theta_call, color='#e67e22', linewidth=2.5)
    axes[1, 0].fill_between(S, theta_call, alpha=0.3, color='#e67e22')
    axes[1, 0].axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    axes[1, 0].axvline(x=K, color='gray', linestyle='--', linewidth=0.5)
    axes[1, 0].set_xlabel('Stock Price ($)')
    axes[1, 0].set_ylabel('Theta ($/day)')
    axes[1, 0].set_title('Theta (Time Decay)', fontsize=12, fontweight='bold')
    
    # Vega
    axes[1, 1].plot(S, vega, color='#16a085', linewidth=2.5)
    axes[1, 1].fill_between(S, vega, alpha=0.3, color='#16a085')
    axes[1, 1].axvline(x=K, color='gray', linestyle='--', linewidth=0.5)
    axes[1, 1].set_xlabel('Stock Price ($)')
    axes[1, 1].set_ylabel('Vega ($ per 1% IV)')
    axes[1, 1].set_title('Vega (Volatility Sensitivity)', fontsize=12, fontweight='bold')
    
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.set_xlim(70, 130)
    
    plt.suptitle('The Greeks - Option Sensitivities', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'greeks_profiles')


def generate_time_decay_animation():
    """Generate animated GIF showing time decay."""
    print("\n🎬 Generating time decay animation...")
    
    S = np.linspace(70, 130, 200)
    K = 100
    r = 0.05
    sigma = 0.20
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    def init():
        ax.set_xlim(70, 130)
        ax.set_ylim(-5, 25)
        ax.set_xlabel('Stock Price ($)', fontsize=12)
        ax.set_ylabel('Option Value ($)', fontsize=12)
        ax.grid(True, alpha=0.3)
        return []
    
    def animate(frame):
        ax.clear()
        
        days = 60 - frame  # Counting down from 60 days
        T = max(days, 0.01) / 365
        
        call_values = np.array([black_scholes(s, K, T, r, sigma, 'call') for s in S])
        intrinsic = np.maximum(0, S - K)
        time_value = call_values - intrinsic
        
        ax.plot(S, call_values, 'b-', linewidth=2.5, label='Option Value')
        ax.plot(S, intrinsic, 'k--', linewidth=2, label='Intrinsic Value')
        ax.fill_between(S, intrinsic, call_values, alpha=0.3, color='blue', label='Time Value')
        
        ax.axvline(x=K, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
        ax.set_xlim(70, 130)
        ax.set_ylim(-2, 25)
        ax.set_xlabel('Stock Price ($)', fontsize=12)
        ax.set_ylabel('Option Value ($)', fontsize=12)
        ax.set_title(f'Call Option Time Decay - {days} Days to Expiration', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        return []
    
    anim = animation.FuncAnimation(fig, animate, init_func=init, frames=60, interval=100, blit=False)
    
    filepath = os.path.join(OUTPUT_DIR, 'time_decay_animation.gif')
    anim.save(filepath, writer='pillow', fps=10)
    print(f"  ✓ Saved: {filepath}")
    plt.close(fig)


def generate_volatility_impact_animation():
    """Generate animated GIF showing volatility impact."""
    print("\n🎬 Generating volatility impact animation...")
    
    S = np.linspace(70, 130, 200)
    K = 100
    T = 30/365
    r = 0.05
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    def animate(frame):
        ax.clear()
        
        sigma = 0.10 + frame * 0.01  # From 10% to 50%
        
        call_values = np.array([black_scholes(s, K, T, r, sigma, 'call') for s in S])
        put_values = np.array([black_scholes(s, K, T, r, sigma, 'put') for s in S])
        
        ax.plot(S, call_values, color=COLORS['call'], linewidth=2.5, label='Call Value')
        ax.plot(S, put_values, color=COLORS['put'], linewidth=2.5, label='Put Value')
        
        ax.axvline(x=K, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
        ax.set_xlim(70, 130)
        ax.set_ylim(0, 20)
        ax.set_xlabel('Stock Price ($)', fontsize=12)
        ax.set_ylabel('Option Value ($)', fontsize=12)
        ax.set_title(f'Option Values - IV: {sigma*100:.0f}%', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        return []
    
    anim = animation.FuncAnimation(fig, animate, frames=41, interval=100, blit=False)
    
    filepath = os.path.join(OUTPUT_DIR, 'volatility_impact_animation.gif')
    anim.save(filepath, writer='pillow', fps=10)
    print(f"  ✓ Saved: {filepath}")
    plt.close(fig)


def generate_all_strategies_summary():
    """Generate a summary image of all strategies."""
    print("\n📊 Generating strategy summary...")
    
    S = np.linspace(70, 130, 200)
    K = 100
    
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    
    strategies = [
        ('Long Call', np.maximum(0, S - K) - 5),
        ('Long Put', np.maximum(0, K - S) - 5),
        ('Covered Call', S - 100 + 3 - np.maximum(0, S - 105)),
        ('Protective Put', S - 100 - 5 + np.maximum(0, 95 - S)),
        ('Bull Call Spread', np.maximum(0, S - 95) - np.maximum(0, S - 105) - 5),
        ('Bear Put Spread', np.maximum(0, 105 - S) - np.maximum(0, 95 - S) - 5),
        ('Long Straddle', np.maximum(0, S - 100) + np.maximum(0, 100 - S) - 10),
        ('Iron Condor', 5 + np.maximum(0, 85 - S) - np.maximum(0, 90 - S) - np.maximum(0, S - 110) + np.maximum(0, S - 115)),
        ('Long Butterfly', np.maximum(0, S - 90) - 2*np.maximum(0, S - 100) + np.maximum(0, S - 110) - 3),
        ('Calendar Spread', np.sin((S - 100) * 0.1) * 3),  # Simplified
        ('Ratio Spread', np.maximum(0, S - 100) - 2*np.maximum(0, S - 110)),
        ('Collar', S - 100 - 2 - np.maximum(0, S - 110) + np.maximum(0, 90 - S))
    ]
    
    for ax, (title, payoff) in zip(axes.flat, strategies):
        ax.plot(S, payoff, linewidth=2)
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        ax.fill_between(S, payoff, 0, where=payoff > 0, alpha=0.3, color=COLORS['profit'])
        ax.fill_between(S, payoff, 0, where=payoff < 0, alpha=0.3, color=COLORS['loss'])
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlim(70, 130)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.suptitle('Options Strategy Overview', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, 'all_strategies_summary')


def main():
    """Generate all visualizations."""
    print("=" * 60)
    print("  Options Strategy Visualization Generator")
    print("  Based on Natenberg's 'Option Volatility and Pricing'")
    print("=" * 60)
    
    # Static images
    generate_basic_options()
    generate_vertical_spreads()
    generate_straddle_strangle()
    generate_butterfly()
    generate_iron_condor()
    generate_calendar_spread()
    generate_ratio_spreads()
    generate_greeks_chart()
    generate_all_strategies_summary()
    
    # Animated GIFs
    try:
        generate_time_decay_animation()
        generate_volatility_impact_animation()
    except Exception as e:
        print(f"  ⚠ Animation generation failed: {e}")
        print("  (Make sure 'pillow' is installed for GIF support)")
    
    print("\n" + "=" * 60)
    print(f"  ✅ All visualizations saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
