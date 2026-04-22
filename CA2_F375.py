# Project: Indian Stock Market Financial Dashboard
# Course : INT 375 — Data Science Toolbox: Python Programming
# Author : Rajan Kushwaha | Reg. No. 12405087 | LPU
# Data   : Yahoo Finance via yfinance (2024)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

# ── Settings ──
COMPANY_TICKERS = {
    'TCS'      : 'TCS.NS',
    'Infosys'  : 'INFY.NS',
    'Wipro'    : 'WIPRO.NS',
    'HDFC'     : 'HDFCBANK.NS',
    'Reliance' : 'RELIANCE.NS',
}
START_DATE      = '2024-01-01'
END_DATE        = '2024-12-31'
SAVED_DATA_FILE = 'stock_data_2024.xlsx'

COMPANY_COLORS = {
    'TCS'      : '#1565C0',
    'Infosys'  : '#0288D1',
    'Wipro'    : '#2E7D32',
    'HDFC'     : '#E65100',
    'Reliance' : '#6A1B9A',
}
BACKGROUND_COLOR = '#FAFAFA'
ACCENT_COLOR     = '#B71C1C'

plt.rcParams.update({
    'font.family'      : 'DejaVu Sans',
    'font.size'        : 12,
    'axes.titlesize'   : 14,
    'axes.titleweight' : 'bold',
    'axes.labelsize'   : 12,
    'xtick.labelsize'  : 10,
    'ytick.labelsize'  : 10,
    'legend.fontsize'  : 10,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.grid'        : True,
    'grid.alpha'       : 0.35,
    'grid.linestyle'   : '--',
    'figure.facecolor' : BACKGROUND_COLOR,
    'axes.facecolor'   : '#FFFFFF',
})


# ── Data Download ──
def download_from_yahoo():
    all_company_data = []
    print("Downloading stock data from Yahoo Finance...")
    for company_name, ticker_symbol in COMPANY_TICKERS.items():
        print(f"  Downloading {company_name}...")
        raw_data = yf.download(ticker_symbol, start=START_DATE, end=END_DATE,
                               progress=False, auto_adjust=True)
        if raw_data.empty:
            continue
        raw_data = raw_data.reset_index()
        if isinstance(raw_data.columns, pd.MultiIndex):
            raw_data.columns = [col[0] for col in raw_data.columns]
        raw_data = raw_data[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
        raw_data['Company'] = company_name
        all_company_data.append(raw_data)
    combined_df = pd.concat(all_company_data, ignore_index=True)
    combined_df['Date'] = pd.to_datetime(combined_df['Date'])
    combined_df.to_excel(SAVED_DATA_FILE, index=False)
    return combined_df


def load_stock_data():
    if os.path.exists(SAVED_DATA_FILE):
        file_time        = pd.Timestamp(os.path.getmtime(SAVED_DATA_FILE), unit='s')
        hours_since_save = (pd.Timestamp.now() - file_time).seconds / 3600
        if hours_since_save < 24:
            print(f"Loading saved data from '{SAVED_DATA_FILE}' ...")
            return pd.read_excel(SAVED_DATA_FILE, parse_dates=['Date'])
    if YFINANCE_AVAILABLE:
        return download_from_yahoo()
    raise FileNotFoundError("No data found. Run: pip install yfinance")


# ── Load & Feature Engineering ──
df = load_stock_data()
df.dropna(subset=['Close'], inplace=True)

df['Daily_Return'] = df.groupby('Company')['Close'].pct_change() * 100
df['MA_20'] = df.groupby('Company')['Close'].transform(
    lambda x: x.rolling(window=20, min_periods=1).mean())
df['MA_50'] = df.groupby('Company')['Close'].transform(
    lambda x: x.rolling(window=50, min_periods=1).mean())

companies          = [n for n in COMPANY_TICKERS if n in df['Company'].unique()]
price_pivot        = df.pivot_table(index='Date', columns='Company', values='Close')
correlation_matrix = price_pivot.corr()

print(f"Loaded {len(df):,} rows | {len(companies)} companies")
print(f"Period: {df['Date'].min().date()} to {df['Date'].max().date()}")


# ── ML: Linear Regression on TCS ──
ml_company = companies[0]
tcs_data   = df[df['Company'] == ml_company].copy().reset_index(drop=True)
tcs_data['Day']  = np.arange(len(tcs_data))
tcs_data['Lag1'] = tcs_data['Close'].shift(1)
tcs_data['Lag2'] = tcs_data['Close'].shift(2)
tcs_data.dropna(inplace=True)

feature_columns = ['Day', 'Open', 'High', 'Low', 'Volume', 'Lag1', 'Lag2', 'MA_20']
X = tcs_data[feature_columns].values
y = tcs_data['Close'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
ml_model = LinearRegression()
ml_model.fit(X_train, y_train)
y_predicted = ml_model.predict(X_test)

r2   = r2_score(y_test, y_predicted)
rmse = np.sqrt(mean_squared_error(y_test, y_predicted))
print(f"\nML Model — R²: {r2:.4f} | RMSE: Rs. {rmse:.2f}")


# ── Chart Helpers ──
TOTAL_CHARTS = 8
os.makedirs('charts', exist_ok=True)

def save_and_show(fig, chart_number, file_name):
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = f'charts/chart_{chart_number:02d}_{file_name}.png'
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=BACKGROUND_COLOR)
    print(f"\n[Chart {chart_number}/{TOTAL_CHARTS}] Saved -> {save_path}")
    plt.show()
    if chart_number < TOTAL_CHARTS:
        input(f"  Press ENTER for Chart {chart_number + 1}... ")
    else:
        print("\n  All charts done!")

def create_figure(chart_title):
    fig, ax = plt.subplots(figsize=(13, 7), facecolor=BACKGROUND_COLOR)
    fig.suptitle(chart_title, fontsize=15, fontweight='bold', color='#0D1B2A', y=0.98)
    ax.set_facecolor('#FFFFFF')
    return fig, ax


# ── Chart 1: Closing Price Trend ──
fig, ax = create_figure('Stock Closing Price Trend + Moving Averages (2024)')
for company in companies:
    data = df[df['Company'] == company]
    ax.plot(data['Date'], data['Close'], label=company,
            color=COMPANY_COLORS[company], linewidth=2.2, alpha=0.9)
    ax.plot(data['Date'], data['MA_20'], color=COMPANY_COLORS[company],
            linewidth=1.0, linestyle='--', alpha=0.5)
    ax.plot(data['Date'], data['MA_50'], color=COMPANY_COLORS[company],
            linewidth=0.7, linestyle=':', alpha=0.4)
ax.set_xlabel('Date', labelpad=8)
ax.set_ylabel('Closing Price (Rs.)', labelpad=8)
ax.legend(loc='upper left', framealpha=0.7, ncol=5, columnspacing=0.8)
ax.tick_params(axis='x', rotation=20)
ax.xaxis.set_major_locator(plt.MaxNLocator(8))
ax.annotate('Solid = Price   Dashed = 20-day MA   Dotted = 50-day MA',
            xy=(0.01, 0.02), xycoords='axes fraction', fontsize=9, color='#757575', style='italic')
save_and_show(fig, 1, 'closing_price_trend')


# ── Chart 2: Correlation Heatmap ──
fig, ax = create_figure('Correlation Heatmap — Closing Prices (2024)')
sns.heatmap(correlation_matrix, ax=ax, annot=True, fmt='.2f', cmap='RdYlGn',
            linewidths=1.5, linecolor='#F5F5F5',
            annot_kws={'size': 13, 'weight': 'bold'},
            cbar_kws={'shrink': 0.8, 'pad': 0.02}, vmin=-1, vmax=1)
ax.tick_params(axis='x', rotation=35, labelsize=11)
ax.tick_params(axis='y', rotation=0, labelsize=11)
ax.set_xlabel(''); ax.set_ylabel('')
save_and_show(fig, 2, 'correlation_heatmap')


# ── Chart 3: Monthly Trading Volume ──
fig, ax = create_figure('Average Monthly Trading Volume (2024)')
df['Month']    = df['Date'].dt.strftime('%b')
month_order    = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
monthly_volume = df.groupby(['Month', 'Company'])['Volume'].mean().reset_index()
monthly_volume['Month'] = pd.Categorical(monthly_volume['Month'],
                                         categories=month_order, ordered=True)
monthly_volume.sort_values('Month', inplace=True)
num_companies = len(companies)
bar_width     = 0.75 / num_companies
x_positions   = np.arange(len(month_order))
for i, company in enumerate(companies):
    comp_data = monthly_volume[monthly_volume['Company'] == company]
    if comp_data.empty: continue
    offset = i * bar_width - (num_companies - 1) * bar_width / 2
    ax.bar(x_positions + offset, comp_data['Volume'] / 1e6,
           width=bar_width * 0.88, label=company,
           color=COMPANY_COLORS[company], alpha=0.88)
ax.set_xlabel('Month', labelpad=8)
ax.set_ylabel('Average Volume (Millions)', labelpad=8)
ax.set_xticks(x_positions)
ax.set_xticklabels(month_order, rotation=0, fontsize=10)
ax.legend(framealpha=0.7, loc='upper right')
save_and_show(fig, 3, 'monthly_volume')


# ── Chart 4: Daily Returns Histogram ──
fig, ax = create_figure('Distribution of Daily Returns — All Companies (2024)')
for company in companies:
    returns = df[df['Company'] == company]['Daily_Return'].dropna()
    ax.hist(returns, bins=50, alpha=0.55, label=company,
            color=COMPANY_COLORS[company], edgecolor='none')
ax.axvline(0, color=ACCENT_COLOR, linewidth=2.5, linestyle='--', label='Zero Return')
ax.set_xlabel('Daily Return (%)', labelpad=8)
ax.set_ylabel('Frequency', labelpad=8)
ax.legend(framealpha=0.7)
save_and_show(fig, 4, 'returns_histogram')


# ── Chart 5: Volatility Box Plot ──
fig, ax = create_figure('Return Volatility per Company — Box Plot (2024)')
return_data_list = [df[df['Company'] == c]['Daily_Return'].dropna().values for c in companies]
box_plot = ax.boxplot(return_data_list, patch_artist=True, notch=False,
                      medianprops={'color': ACCENT_COLOR, 'linewidth': 3},
                      whiskerprops={'linewidth': 1.5}, capprops={'linewidth': 1.5},
                      flierprops={'marker': 'o', 'markersize': 4, 'alpha': 0.5})
for box, company in zip(box_plot['boxes'], companies):
    box.set_facecolor(COMPANY_COLORS[company])
    box.set_alpha(0.75)
ax.set_xticks(range(1, len(companies) + 1))
ax.set_xticklabels(companies, fontsize=12)
ax.set_ylabel('Daily Return (%)', labelpad=8)
for i, returns in enumerate(return_data_list, start=1):
    ax.scatter(i, np.mean(returns), color='white', s=60, zorder=5,
               edgecolors='black', linewidths=1.2)
ax.annotate('White dot = mean | Red line = median',
            xy=(0.01, 0.02), xycoords='axes fraction', fontsize=9, color='#757575', style='italic')
save_and_show(fig, 5, 'box_plot_volatility')


# ── Chart 6: ML Predicted vs Actual ──
fig, ax = create_figure(f'ML: Predicted vs Actual Price — {ml_company} (2024)')
ax.scatter(y_test, y_predicted, color=COMPANY_COLORS[ml_company],
           alpha=0.65, s=45, edgecolors='none', zorder=3, label='Predictions')
min_price = min(y_test.min(), y_predicted.min()) * 0.995
max_price = max(y_test.max(), y_predicted.max()) * 1.005
ax.plot([min_price, max_price], [min_price, max_price],
        color=ACCENT_COLOR, linewidth=2.5, linestyle='--', label='Perfect Prediction Line')
ax.set_xlabel('Actual Price (Rs.)', labelpad=8)
ax.set_ylabel('Predicted Price (Rs.)', labelpad=8)
ax.text(0.05, 0.92, f'R\u00b2 Score = {r2:.4f}', transform=ax.transAxes,
        fontsize=12, color='#1B5E20', fontweight='bold')
ax.text(0.05, 0.84, f'RMSE = Rs. {rmse:.2f}', transform=ax.transAxes,
        fontsize=12, color=ACCENT_COLOR, fontweight='bold')
ax.legend(fontsize=11)
save_and_show(fig, 6, 'ml_predicted_vs_actual')


# ── Chart 7: Outlier Detection (IQR) ──
fig, ax = create_figure(f'Outlier Detection — {ml_company} Daily Returns (IQR, 2024)')
tcs_returns = df[df['Company'] == ml_company]['Daily_Return'].dropna().reset_index(drop=True)
Q1  = tcs_returns.quantile(0.25)
Q3  = tcs_returns.quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
lower_bound = Q1 - 1.5 * IQR
is_outlier  = (tcs_returns < lower_bound) | (tcs_returns > upper_bound)
ax.scatter(tcs_returns.index[~is_outlier], tcs_returns[~is_outlier],
           color='#1565C0', alpha=0.45, s=14, label='Normal days', edgecolors='none')
ax.scatter(tcs_returns.index[is_outlier], tcs_returns[is_outlier],
           color=ACCENT_COLOR, alpha=0.95, s=60, zorder=5,
           label=f'Outliers ({is_outlier.sum()} days)', edgecolors='none')
ax.axhline(upper_bound, color='#F57C00', linewidth=1.5,
           linestyle='--', label=f'Upper Bound = {upper_bound:.2f}%')
ax.axhline(lower_bound, color='#F57C00', linewidth=1.5,
           linestyle='-.', label=f'Lower Bound = {lower_bound:.2f}%')
ax.set_xlabel('Trading Day Number', labelpad=8)
ax.set_ylabel('Daily Return (%)', labelpad=8)
ax.legend(framealpha=0.7, fontsize=10)
save_and_show(fig, 7, 'outlier_detection')


# ── Chart 8: Hypothesis Testing ──
fig, ax = create_figure('Average Daily Return & Hypothesis Testing (2024)')
avg_returns    = df.groupby('Company')['Daily_Return'].mean().loc[companies]
std_returns    = df.groupby('Company')['Daily_Return'].std().loc[companies]
count_obs      = df.groupby('Company')['Daily_Return'].count().loc[companies]
standard_error = std_returns / np.sqrt(count_obs)

bars = ax.bar(range(len(companies)), avg_returns,
              color=[COMPANY_COLORS[c] for c in companies],
              alpha=0.85, edgecolor='white', linewidth=0.5, width=0.5)
ax.errorbar(range(len(companies)), avg_returns,
            yerr=standard_error * 1.96, fmt='none',
            color='#212121', capsize=7, linewidth=2, capthick=2)
ax.axhline(0, color=ACCENT_COLOR, linewidth=2, linestyle='--')
for i, (bar, value) in enumerate(zip(bars, avg_returns)):
    offset = standard_error.iloc[i] * 1.96 + 0.006
    y_pos  = value + offset if value >= 0 else value - offset - 0.025
    ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f'{value:.4f}%',
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='#212121')

# Shapiro-Wilk Test
print("\n── Shapiro-Wilk Normality Test ──")
for company in companies:
    company_returns = df[df['Company'] == company]['Daily_Return'].dropna()
    _, p_val        = stats.shapiro(company_returns[:50])
    print(f"  {company:<12} p={p_val:.4f}  {'Normal' if p_val > 0.05 else 'Not normal'}")

# Independent t-test
ranked    = avg_returns.sort_values(ascending=False)
returns_A = df[df['Company'] == ranked.index[0]]['Daily_Return'].dropna()
returns_B = df[df['Company'] == ranked.index[1]]['Daily_Return'].dropna()
t_stat, p_val = stats.ttest_ind(returns_A, returns_B)
print(f"\n── t-test: {ranked.index[0]} vs {ranked.index[1]} ──")
print(f"  t={t_stat:.4f}  p={p_val:.4f}")
print(f"  {'Significant difference' if p_val < 0.05 else 'No significant difference'}")

ax.set_xticks(range(len(companies)))
ax.set_xticklabels(companies, fontsize=12)
ax.set_ylabel('Average Daily Return (%)', labelpad=8)
ax.annotate('Error bars = 95% Confidence Interval',
            xy=(0.01, 0.02), xycoords='axes fraction', fontsize=9, color='#757575', style='italic')
save_and_show(fig, 8, 'hypothesis_testing')


# ── Summary ──
print("\n" + "=" * 50)
print("  Project Complete — CA_375")
print("=" * 50)
print(f"  Companies : {', '.join(companies)}")
print(f"  Period    : {START_DATE} to {END_DATE}")
print(f"  Charts    : {TOTAL_CHARTS} saved in charts/")
print(f"  ML (TCS)  : R²={r2:.4f}  RMSE=Rs.{rmse:.2f}")
print("=" * 50)
