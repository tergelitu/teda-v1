import plotly.graph_objects as go
import plotly.io as pio
from ipywidgets import interact, widgets
import pandas as pd
import numpy as np
import ruptures as rpt
from IPython.display import display, HTML, clear_output
from sklearn.decomposition import PCA
from pandas.api.types import is_numeric_dtype, is_datetime64_any_dtype
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from statsmodels.tsa.seasonal import STL
from plotly.subplots import make_subplots
from statsmodels.tsa.filters.hp_filter import hpfilter

#feature 1
def overview_table(df, date_col=None, target_col=None, exclude_cols=None):
    result = []
    n_rows = len(df)

    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df['__month__'] = df[date_col].dt.to_period('M')

    if exclude_cols is None:
        exclude_cols = []
    target_available = target_col is not None and target_col in df.columns
    target_series = df[target_col] if target_available else None
    for col in df.columns:
        if col == date_col or col == '__month__' or col in exclude_cols:
            continue
        feature_type = 'date' if is_datetime64_any_dtype(df[col]) else ('numerical' if is_numeric_dtype(df[col]) else 'categorical')
        unique_pct = df[col].nunique() / n_rows * 100 if n_rows else 0
        missing_pct = df[col].isna().sum() / n_rows * 100 if n_rows else 0
        zero_pct = (df[col] == 0).sum() / n_rows * 100 if feature_type == 'numerical' and n_rows else None
        volatility = None
        if feature_type == 'numerical':
            mean = df[col].mean()
            std = df[col].std()
            volatility = std / mean if mean != 0 else np.nan

        avg_monthly_psi = None
        if date_col is not None and feature_type == 'numerical':
            psi_list = []
            months = df['__month__'].dropna().unique()
            base = df[df['__month__'] == months[0]][col].dropna()
            for m in months[1:]:
                curr = df[df['__month__'] == m][col].dropna()
                psi = population_stability_index(base, curr)
                psi_list.append(psi)
            if psi_list:
                avg_monthly_psi = np.mean(psi_list)

        abs_corr_with_target = None
        if target_available and feature_type == 'numerical' and is_numeric_dtype(target_series):
            try:
                corr = df[[col, target_col]].dropna().corr().iloc[0,1]
                abs_corr_with_target = abs(corr)
            except Exception:
                abs_corr_with_target = None
        result.append({
            'feature_name': col,
            'feature_type': feature_type,
            'unique_pct': f"{unique_pct:.1f}%",
            'missing_pct': f"{missing_pct:.1f}%",
            'zero_pct': f"{zero_pct:.1f}%" if zero_pct is not None else '',
            'volatility': volatility if volatility is not None and not np.isnan(volatility) else np.nan,
            'avg_monthly_psi': avg_monthly_psi if avg_monthly_psi is not None and not np.isnan(avg_monthly_psi) else np.nan,
            'abs_corr_with_target': abs_corr_with_target if abs_corr_with_target is not None and not np.isnan(abs_corr_with_target) else np.nan
        })

    res_df = pd.DataFrame(result)

    def highlight_vol(val):
        try:
            return 'background-color: #FED7AA; color: black' if pd.notnull(val) and val > 1 else ''
        except:
            return ''
    def highlight_psi(val):
        try:
            return 'background-color: #FED7AA; color: black' if pd.notnull(val) and val > 0.05 else ''
        except:
            return ''
        
    styler = res_df.style.applymap(highlight_vol, subset=['volatility'])
    styler = styler.applymap(highlight_psi, subset=['avg_monthly_psi'])
    styler = styler.background_gradient(subset=['abs_corr_with_target'], cmap="Purples")

    styler.format({
        'volatility': lambda x: f"{x:.2f}" if pd.notnull(x) else '',
        'avg_monthly_psi': lambda x: f"{x:.2f}" if pd.notnull(x) else '',
        'abs_corr_with_target': lambda x: f"{x:.2f}" if pd.notnull(x) else ''
    })
    display(HTML(styler.to_html()))
    #display(res_df)

def population_stability_index(base, curr, bins=10):

    if len(base) == 0 or len(curr) == 0:
        return np.nan
    base_counts, bin_edges = np.histogram(base, bins=bins)
    curr_counts, _ = np.histogram(curr, bins=bin_edges)
    base_pct = base_counts / base_counts.sum()
    curr_pct = curr_counts / curr_counts.sum()
    psi = np.sum((base_pct - curr_pct) * np.log((base_pct + 1e-6) / (curr_pct + 1e-6)))
    return psi

# feature 2
def plot_monthly_psi(df, date_col, feature_col=None):

    if date_col not in df.columns:
        raise ValueError(f"{date_col} not found in DataFrame.")
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df['__month__'] = df[date_col].dt.to_period('M')
    num_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != date_col]

    def _plot(col):
        months = sorted(df['__month__'].dropna().unique())
        if len(months) < 2:
            print(f"Not enough months to calculate PSI for {col}.")
            return
        base = df[df['__month__'] == months[0]][col].dropna()
        psi_vals = []
        psi_months = []
        for m in months[1:]:
            curr = df[df['__month__'] == m][col].dropna()
            psi = population_stability_index(base, curr)
            psi_vals.append(psi)
            psi_months.append(str(m))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=psi_months, y=psi_vals, mode='lines+markers', name=f'PSI: {col}', line=dict(color='#8B5CF6')))

        fig.add_shape(type="line", x0=psi_months[0], x1=psi_months[-1], y0=0.05, y1=0.05,
                      line=dict(color="#F97316", width=2, dash="dash"), xref="x", yref="y")
        fig.add_shape(type="line", x0=psi_months[0], x1=psi_months[-1], y0=0.1, y1=0.1,
                      line=dict(color="#F97316", width=2, dash="dash"), xref="x", yref="y")
        fig.update_layout(
            title=f'Monthly PSI for {col}',
            xaxis_title='Month',
            yaxis_title='PSI',
            template='plotly_white',
            xaxis_showgrid=False,
            yaxis_showgrid=False,
            height = 450,
            width = 900
        )
        fig.show()

    if not feature_col:
        raise ValueError("You must specify a feature_col (numerical column) to plot.")
    if feature_col not in df.columns:
        raise ValueError(f"{feature_col} not found in DataFrame.")
    if not np.issubdtype(df[feature_col].dtype, np.number):
        raise ValueError(f"{feature_col} is not a numerical column.")
    _plot(feature_col)

# feature 3
def plot_monthly_pca(df, date_col, feature_cols=None, exclude_cols=None, color_by_month=True, n_components=3):

    if date_col not in df.columns:
        raise ValueError(f"{date_col} not found in DataFrame.")
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df['__month__'] = df[date_col].dt.to_period('M')

    if exclude_cols is None:
        exclude_cols = []
    exclude = set([date_col, '__month__'] + list(exclude_cols))
    if feature_cols is None:
        feature_cols = [
            col for col in df.columns
            if col not in exclude and is_numeric_dtype(df[col])
        ]

    plot_df = df.copy()
    plot_df[feature_cols] = plot_df[feature_cols].fillna(0)
    
    months = sorted(plot_df['__month__'].dropna().unique())
    if len(months) < 2:
        raise ValueError("Not enough months for PCA plot.")
    
    monthly_means = []
    month_labels = []
    for m in months:
        month_data = plot_df[plot_df['__month__'] == m][feature_cols]
        if len(month_data) > 0:
            monthly_means.append(month_data.mean().values)
            month_labels.append(str(m))
    
    monthly_means_df = pd.DataFrame(monthly_means, columns=feature_cols)
    
    pca = PCA(n_components=3)
    pcs = pca.fit_transform(monthly_means_df)
    pc1, pc2, pc3 = pcs[:, 0], pcs[:, 1], pcs[:, 2]

    color_values = list(range(len(month_labels)))

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=pc1, y=pc2, z=pc3,
        mode='lines+markers',
        marker=dict(
            size=7, 
            color=color_values,
            colorscale='Purples',
            showscale=True,
            colorbar=dict(title='Time')
        ),
        line=dict(color='#8B5CF6', width=3),
        name='Monthly Mean',
        text=month_labels
    ))

    fig.update_layout(
        title='PCA 3D Scatter Plot (PC1, PC2, PC3)',
        scene=dict(
            xaxis_title='PC1',
            yaxis_title='PC2',
            zaxis_title='PC3',
        ),
        legend_title='',
        template='plotly_white',
        height=900,
        width=900
    )
    fig.show()

    distances = []
    distance_labels = []
    for i in range(len(pc1) - 1):
        dist = np.sqrt((pc1[i+1] - pc1[i])**2 + (pc2[i+1] - pc2[i])**2 + (pc3[i+1] - pc3[i])**2)
        distances.append(dist)
        distance_labels.append(f"{month_labels[i]} → {month_labels[i+1]}")

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=distance_labels,
        y=distances,
        marker=dict(color='#A78BFA'),
        name='Travel Distance'
    ))

    fig2.update_layout(
        title='Monthly Travel Distance in PCA Space',
        xaxis_title='Month Transition',
        yaxis_title='Euclidean Distance',
        template='plotly_white',
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        height=450,
        width=900
    )
    fig2.show()

# feature 4
def detect_change_points(df, date_col, feature_col, method='pelt', model='l2', n_bkps=None, pen=None, min_size=2, jump=1):
    """
    Detect and visualize structural breakpoints in a time series feature.
    
    Parameters:
    - method: 'pelt' (automatic), 'binseg' (requires n_bkps), or 'dynp' (requires n_bkps)
    - model: 'l1', 'l2' (faster), 'rbf' (slower), 'normal', etc.
    - n_bkps: number of breakpoints (for binseg/dynp)
    - pen: penalty value (for pelt, default 10)
    - min_size: minimum segment length (default 2)
    - jump: subsample (jump=5 means use every 5th point for speed)
    """

    if date_col not in df.columns or feature_col not in df.columns:
        raise ValueError(f"{date_col} or {feature_col} not found.")
    
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df['__month__'] = df[date_col].dt.to_period('M')
    
    monthly_df = df.groupby('__month__')[feature_col].mean().reset_index()
    monthly_df = monthly_df.dropna()
    
    signal = monthly_df[feature_col].values.reshape(-1, 1)
    months = monthly_df['__month__'].astype(str).values
    
    if method == 'pelt':
        algo = rpt.Pelt(model=model, min_size=min_size, jump=jump).fit(signal)
        bkps = algo.predict(pen=pen if pen else 10)
    elif method == 'binseg':
        if n_bkps is None:
            n_bkps = 3
        algo = rpt.Binseg(model=model, min_size=min_size, jump=jump).fit(signal)
        bkps = algo.predict(n_bkps=n_bkps)
    elif method == 'dynp':
        if n_bkps is None:
            n_bkps = 3
        algo = rpt.Dynp(model=model, min_size=min_size, jump=jump).fit(signal)
        bkps = algo.predict(n_bkps=n_bkps)
    else:
        raise ValueError("method must be 'pelt', 'binseg', or 'dynp'")
    
    bkps = [b for b in bkps if b < len(signal)]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=months, y=signal.flatten(),
        mode='lines+markers',
        name=feature_col,
        line=dict(color='#8B5CF6', width=2),
        marker=dict(size=5)
    ))
    
    for bkp in bkps:
        bkp_month = months[bkp]
        fig.add_shape(
            type="line",
            x0=bkp_month, x1=bkp_month,
            y0=0, y1=1,
            yref='paper',
            line=dict(color='#F97316', width=2, dash='dash')
        )
        fig.add_annotation(
            x=bkp_month,
            y=1,
            yref='paper',
            text='Break',
            showarrow=False,
            yshift=10
        )
    
    fig.update_layout(
        title=f'Structural Breakpoints: {feature_col} ({len(bkps)} breaks detected)',
        xaxis_title='Month',
        yaxis_title=feature_col,
        template='plotly_white',
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        height=450,
        width=900
    )
    fig.show()

# feature 5
def plot_monthly_importance(df, date_col, target_col, feature_name, exclude_cols=None):

    try:
        import xgboost as xgb
    except ImportError:
        xgb = None
    
    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(f"{date_col} or {target_col} not found.")
    
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df['__month__'] = df[date_col].dt.to_period('M')
    
    if exclude_cols is None:
        exclude_cols = []
    exclude = set([date_col, '__month__', target_col] + list(exclude_cols))
    
    feature_cols = [col for col in df.columns if col not in exclude and is_numeric_dtype(df[col])]
    
    if feature_name not in feature_cols:
        raise ValueError(f"{feature_name} not in feature columns.")
    
    is_classification = df[target_col].nunique() < 20
    
    months = sorted(df['__month__'].dropna().unique())
    month_labels = []
    rf_importance = []
    xgb_importance = []
    
    for m in months:
        month_data = df[df['__month__'] == m].dropna(subset=feature_cols + [target_col])
        
        month_labels.append(str(m))
        
        if len(month_data) < 5:
            rf_importance.append(np.nan)
            xgb_importance.append(np.nan)
            continue
        
        X = month_data[feature_cols].fillna(0)
        y = month_data[target_col]
        
        try:
            if is_classification:
                rf_model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
            else:
                rf_model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
            rf_model.fit(X, y)
            feature_idx = feature_cols.index(feature_name)
            rf_importance.append(rf_model.feature_importances_[feature_idx])
        except Exception:
            rf_importance.append(np.nan)
        
        if xgb:
            try:
                if is_classification:
                    xgb_model = xgb.XGBClassifier(n_estimators=50, max_depth=5, random_state=42, verbosity=0)
                else:
                    xgb_model = xgb.XGBRegressor(n_estimators=50, max_depth=5, random_state=42, verbosity=0)
                xgb_model.fit(X, y)
                feature_idx = feature_cols.index(feature_name)
                xgb_importance.append(xgb_model.feature_importances_[feature_idx])
            except Exception:
                xgb_importance.append(np.nan)
        else:
            xgb_importance.append(np.nan)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=month_labels, y=rf_importance,
        mode='lines+markers',
        name='RandomForest',
        line=dict(color='#8B5CF6', width=2),
        marker=dict(size=6)
    ))
    
    if xgb:
        fig.add_trace(go.Scatter(
            x=month_labels, y=xgb_importance,
            mode='lines+markers',
            name='XGBoost',
            line=dict(color='#C4B5FD', width=2),
            marker=dict(size=6)
        ))
    
    fig.update_layout(
        title=f'Feature Importance Evolution: {feature_name}',
        xaxis_title='Month',
        yaxis_title='Feature Importance',
        template='plotly_white',
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        height=500,
        width=900,
        legend=dict(x=0.02, y=0.98)
    )
    fig.show()

# feature 6
def plot_monthly_trend(df, date_col, feature_col, hp_lambda=1600, period=12):
    """
    Decompose a feature using Hodrick-Prescott filter to separate trend and cycle components.
    Then apply STL on the cycle to extract seasonal patterns.
    
    Parameters:
    - hp_lambda: HP filter smoothing parameter (1600 for monthly, 14400 for annual)
    - period: seasonality period for extracting seasonal from cycle (default 12)
    """
    
    if date_col not in df.columns or feature_col not in df.columns:
        raise ValueError(f"{date_col} or {feature_col} not found.")
    
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df['__month__'] = df[date_col].dt.to_period('M')
    
    monthly_df = df.groupby('__month__')[feature_col].mean().reset_index()
    monthly_df = monthly_df.dropna()
    monthly_df['month_str'] = monthly_df['__month__'].astype(str)
    
    if len(monthly_df) < max(period * 2, 10):
        raise ValueError(f"Need at least {max(period * 2, 10)} months for decomposition.")
    
    ts = monthly_df.set_index('__month__')[feature_col]
    ts.index = ts.index.to_timestamp()
    
    hp_cycle, hp_trend = hpfilter(ts, lamb=hp_lambda)
    
    seasonal_period = period if period % 2 == 1 else period + 1
    stl = STL(hp_cycle, seasonal=seasonal_period, robust=True)
    cycle_decomp = stl.fit()
    
    seasonal = cycle_decomp.seasonal
    residual = cycle_decomp.resid
    
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=('Original', 'HP Trend', 'Seasonal (from Cycle)', 'Residual'),
        vertical_spacing=0.06
    )
    
    months = monthly_df['month_str'].values
    
    fig.add_trace(go.Scatter(
        x=months, y=ts.values,
        mode='lines+markers',
        name='Original',
        line=dict(color='#8B5CF6', width=2),
        marker=dict(size=4),
        showlegend=False
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=months, y=hp_trend.values,
        mode='lines',
        name='HP Trend',
        line=dict(color='#8B5CF6', width=2),
        showlegend=False
    ), row=2, col=1)
    
    fig.add_trace(go.Scatter(
        x=months, y=seasonal.values,
        mode='lines',
        name='Seasonal',
        line=dict(color='#A78BFA', width=2),
        fill='tozeroy',
        showlegend=False
    ), row=3, col=1)
    
    fig.add_trace(go.Scatter(
        x=months, y=residual.values,
        mode='markers',
        name='Residual',
        marker=dict(color='#F97316', size=4),
        showlegend=False
    ), row=4, col=1)
    
    fig.add_hline(y=0, line=dict(color='gray', width=1, dash='dash'), row=3, col=1)
    fig.add_hline(y=0, line=dict(color='gray', width=1, dash='dash'), row=4, col=1)
    
    fig.update_xaxes(title_text='Month', row=4, col=1)
    fig.update_yaxes(title_text='Value', row=1, col=1)
    fig.update_yaxes(title_text='Trend', row=2, col=1)
    fig.update_yaxes(title_text='Seasonal', row=3, col=1)
    fig.update_yaxes(title_text='Residual', row=4, col=1)
    
    fig.update_layout(
        title=f'HP Filter Decomposition: {feature_col}',
        template='plotly_white',
        height=800,
        width=900,
        showlegend=False,
        xaxis_showgrid=False,
        yaxis_showgrid=False
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    fig.show()