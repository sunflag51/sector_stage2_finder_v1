from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


SECTORS = {
    "XLB": "素材", "XLC": "通信サービス", "XLE": "エネルギー",
    "XLF": "金融", "XLI": "資本財", "XLK": "情報技術",
    "XLP": "生活必需品", "XLRE": "不動産", "XLU": "公益事業",
    "XLV": "ヘルスケア", "XLY": "一般消費財",
}

st.set_page_config(page_title="米国セクター改善・第2ステージ探索", page_icon="📈", layout="wide")
st.title("米国セクター改善・第2ステージ探索")
st.caption("市場が弱い中で改善し始めたセクターを探し、週足の抵抗も確認して個別株候補を調べます。")


def clean_frame(frame: pd.DataFrame | None, ticker: str) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("価格データが空です")
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if ticker in frame.columns.get_level_values(level):
                frame = frame.xs(ticker, axis=1, level=level)
                break
    wanted = ["Open", "High", "Low", "Close", "Volume"]
    if not set(wanted[:4]).issubset(frame.columns):
        raise ValueError("必要な価格列がありません")
    out = frame.reindex(columns=wanted).apply(pd.to_numeric, errors="coerce")
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out.sort_index()
    out = out.loc[(out[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    out = out.loc[~out.index.duplicated(keep="last")]
    # Exclude an in-progress U.S. daily candle. On an early-close day this can
    # conservatively omit that session until 16:00 ET; the date is never guessed.
    now = pd.Timestamp.now(tz="America/New_York")
    cutoff = now.date()
    if now.weekday() < 5 and now.hour * 60 + now.minute < 16 * 60:
        cutoff = (now.normalize() - pd.Timedelta(days=1)).date()
    return out.loc[:pd.Timestamp(cutoff)]


@st.cache_data(ttl=3600, show_spinner=False)
def download_prices(tickers: tuple[str, ...], period: str = "5y") -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    tickers = tuple(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    result: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    if not tickers:
        return result, errors
    try:
        raw = yf.download(list(tickers), period=period, interval="1d", auto_adjust=True,
                          group_by="ticker", progress=False, threads=True, timeout=20)
    except Exception:
        raw = None
    for ticker in tickers:
        try:
            if raw is None:
                raise ValueError("一括取得に失敗")
            result[ticker] = clean_frame(raw.copy(), ticker)
            if result[ticker].empty:
                raise ValueError("有効な価格データがありません")
        except Exception as first_error:
            try:
                single = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True, timeout=20)
                result[ticker] = clean_frame(single, ticker)
                if result[ticker].empty:
                    raise ValueError("有効な価格データがありません")
            except Exception as exc:
                result.pop(ticker, None)
                errors[ticker] = f"{first_error}; {exc}"
    return result, errors


def rolling_mid(high: pd.Series, low: pd.Series, n: int) -> pd.Series:
    return (high.rolling(n, min_periods=n).max() + low.rolling(n, min_periods=n).min()) / 2


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    c, h, l, v = x.Close, x.High, x.Low, x.Volume
    for n in (20, 50, 200):
        x[f"MA{n}"] = c.rolling(n, min_periods=n).mean()
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    x["ATR14"] = tr.rolling(14, min_periods=14).mean()
    span = (h-l).replace(0, np.nan)
    clv = ((2*c-h-l)/span).replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1, 1)
    vol = v.where(v > 0)
    x["CMF20"] = (clv*vol).rolling(20, min_periods=20).sum() / vol.rolling(20, min_periods=20).sum()
    direction = np.sign(c.diff()).fillna(0)
    x["OBV"] = (direction*vol.fillna(0)).cumsum()
    x["ADL"] = (clv*vol.fillna(0)).cumsum()
    avgvol = vol.rolling(20, min_periods=20).mean()
    x["OBV20_change"] = (x.OBV-x.OBV.shift(20))/avgvol
    x["ADL20_change"] = (x.ADL-x.ADL.shift(20))/avgvol
    # Ichimoku values are aligned to the dates where they are drawn on a standard chart.
    tenkan = rolling_mid(h, l, 9)
    kijun = rolling_mid(h, l, 26)
    x["雲A"] = ((tenkan+kijun)/2).shift(26)
    x["雲B"] = rolling_mid(h, l, 52).shift(26)
    x["雲上"] = x[["雲A", "雲B"]].max(axis=1)
    x["雲下"] = x[["雲A", "雲B"]].min(axis=1)
    x["RSI"] = np.nan  # Not used in the screening rules.
    return x


def weekly_bars(df: pd.DataFrame, confirmed_only: bool = True) -> pd.DataFrame:
    w = df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    counts = df.Close.resample("W-FRI").count()
    w = w.loc[counts > 0]
    # Until a Friday close is available, the current weekly candle is provisional.
    if confirmed_only and len(df) and df.index[-1].weekday() != 4 and len(w):
        w = w.iloc[:-1]
    return w


def ret(series: pd.Series, sessions: int) -> float:
    if len(series) <= sessions or not np.isfinite(series.iloc[-1]) or not np.isfinite(series.iloc[-1-sessions]):
        return np.nan
    return float((series.iloc[-1]/series.iloc[-1-sessions]-1)*100)


def metric_last(series: pd.Series) -> float:
    x = series.dropna()
    return float(x.iloc[-1]) if len(x) else np.nan


def build_summary(prices: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    spy = prices.get("SPY")
    rows = []
    enriched: dict[str, pd.DataFrame] = {}
    if spy is None:
        return pd.DataFrame(), enriched
    for etf, name in SECTORS.items():
        raw = prices.get(etf)
        if raw is None:
            rows.append({"ETF": etf, "セクター": name, "状態": "データ不足"})
            continue
        x = add_indicators(raw)
        enriched[etf] = x
        shared = pd.concat([x.Close.rename("sector"), spy.Close.rename("spy")], axis=1).dropna()
        if len(shared) < 210:
            rows.append({"ETF": etf, "セクター": name, "状態": "比較データ不足", "データ最終日": str(x.index[-1].date())})
            continue
        ratio = shared.sector/shared.spy
        rs_line = ratio/ratio.iloc[0]*100
        rs20 = ret(ratio, 20)
        rs60 = ret(ratio, 60)
        rs_accel = rs20-ret(ratio.iloc[:-5], 20) if len(ratio) > 25 else np.nan
        daily_ret20 = ret(shared.sector, 20)
        spy_ret20 = ret(shared.spy, 20)
        daily = x.loc[:shared.index[-1]]
        w = weekly_bars(daily)
        wi = add_indicators(w) if len(w) else pd.DataFrame()
        wclose = metric_last(w.Close) if len(w) else np.nan
        wma = metric_last(w.Close.rolling(30, min_periods=30).mean()) if len(w) else np.nan
        wma4 = metric_last(w.Close.rolling(30, min_periods=30).mean().diff(4)) if len(w) else np.nan
        weekly_cloud_top = metric_last(wi["雲上"]) if len(wi) else np.nan
        weekly_cloud_bottom = metric_last(wi["雲下"]) if len(wi) else np.nan
        weekly_vol = metric_last(w.Volume)
        prev12_high = metric_last(w.High.shift(1).rolling(12, min_periods=12).max()) if len(w) else np.nan
        prior10_vol = metric_last(w.Volume.shift(1).rolling(10, min_periods=10).mean()) if len(w) else np.nan
        wvol_ratio = weekly_vol/prior10_vol if prior10_vol and np.isfinite(prior10_vol) else np.nan
        cmf = metric_last(daily.CMF20)
        cmf_delta5 = metric_last(daily.CMF20-daily.CMF20.shift(5))
        obv20 = metric_last(daily.OBV20_change)
        obv_delta5 = metric_last(daily.OBV20_change-daily.OBV20_change.shift(5))
        adl20 = metric_last(daily.ADL20_change)
        adl_delta5 = metric_last(daily.ADL20_change-daily.ADL20_change.shift(5))
        close = metric_last(daily.Close)
        ma20, ma50 = metric_last(daily.MA20), metric_last(daily.MA50)
        cloud_top = metric_last(daily["雲上"])
        cloud_bottom = metric_last(daily["雲下"])
        atr = metric_last(daily.ATR14)
        drawdown = metric_last((shared.sector/shared.sector.rolling(252, min_periods=1).max()-1)*100)
        conditions = {
            "20日RSがプラス": rs20 > 0,
            "20日RSが5日前より改善": rs_accel > 0,
            "終値が20日線以上": close >= ma20,
            "終値が50日線以上": close >= ma50,
        }
        improvement_n = sum(bool(v) for v in conditions.values())
        if all(np.isfinite(v) for v in (wclose, wma, wma4, weekly_cloud_top, prev12_high, wvol_ratio)):
            stage2 = (wclose > wma and wma4 > 0 and wclose > prev12_high and
                      wclose > weekly_cloud_top and wvol_ratio >= 1.5)
        else:
            stage2 = False
        if stage2:
            state = "第2ステージ初期・週足確認"
        elif improvement_n >= 3:
            state = "改善初期候補"
        elif daily_ret20 > spy_ret20:
            state = "市場より底堅い・上昇未確認"
        else:
            state = "改善条件不足"
        if np.isfinite(cloud_top) and np.isfinite(close) and np.isfinite(atr) and atr > 0:
            if cloud_bottom <= close <= cloud_top:
                cloud_note, cloud_atr = "日足が雲の中", 0.0
            elif cloud_top > close:
                cloud_atr = (cloud_top-close)/atr
                cloud_note = "日足の雲が上に近い" if cloud_atr <= 1 else "日足の雲が上にある"
            else:
                cloud_atr = (close-cloud_top)/atr
                cloud_note = "日足は雲の上"
        else:
            cloud_note, cloud_atr = "雲データ不足", np.nan
        rows.append({
            "ETF": etf, "セクター": name, "状態": state, "成立数": f"{improvement_n}/4",
            "5日RS(%)": ret(ratio, 5), "20日RS(%)": rs20, "60日RS(%)": rs60,
            "20日RSの5日改善(ポイント)": rs_accel, "20日株価(%)": daily_ret20,
            "SPY20日(%)": spy_ret20, "市場下落比底堅さ(ポイント)": daily_ret20-spy_ret20,
            "週終値": wclose, "30週線": wma, "30週線4週変化": wma4,
            "上抜け基準": prev12_high, "週出来高比": wvol_ratio,
            "週足雲上限": weekly_cloud_top, "週足雲下限": weekly_cloud_bottom,
            "日足雲状況": cloud_note, "雲までATR": cloud_atr,
            "CMF20": cmf, "CMF20の5日変化": cmf_delta5,
            "OBV20変化(平均出来高換算)": obv20, "OBV20の5日変化": obv_delta5,
            "A/D20変化(平均出来高換算)": adl20, "A/D20の5日変化": adl_delta5,
            "252日高値から(%)": drawdown, "データ最終日": str(daily.index[-1].date()),
            "RSライン": rs_line,
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        table["_rank"] = table["20日RS(%)"].fillna(-999)
        table = table.sort_values("_rank", ascending=False).drop(columns="_rank").reset_index(drop=True)
    return table, enriched


def cloud_label(close: float, top: float, bottom: float) -> str:
    if not all(np.isfinite(v) for v in (close, top, bottom)):
        return "雲の判定に必要なデータが不足"
    if close > top:
        return "雲の上"
    if close < bottom:
        return "雲の下"
    return "雲の中"


def price_cloud_chart(df: pd.DataFrame, title: str, timeframe: str = "日足") -> go.Figure:
    if timeframe == "週足":
        bars = weekly_bars(df)
        x = add_indicators(bars)
        ma = bars.Close.rolling(30, min_periods=30).mean()
        ma_name = "30週線"
    else:
        x = add_indicators(df)
        bars = x
        ma = x.MA50
        ma_name = "50日線"
    x = x.tail(180)
    ma = ma.reindex(x.index)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=x.index, open=x.Open, high=x.High, low=x.Low, close=x.Close,
                                 name="価格", increasing_line_color="#d62728", decreasing_line_color="#16834a"))
    fig.add_trace(go.Scatter(x=x.index, y=ma, name=ma_name, line=dict(color="#2878b5", width=1.5)))
    fig.add_trace(go.Scatter(x=x.index, y=x["雲A"], name="一目・雲A", line=dict(color="#8c62aa", width=0.8),
                             fill=None, connectgaps=False))
    fig.add_trace(go.Scatter(x=x.index, y=x["雲B"], name="一目・雲B", line=dict(color="#b28bc7", width=0.8),
                             fill="tonexty", fillcolor="rgba(145,105,170,0.16)", connectgaps=False))
    fig.update_layout(title=title, height=500, paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color="#111"), xaxis_rangeslider_visible=False, legend=dict(orientation="h"),
                      margin=dict(l=20, r=20, t=60, b=30))
    fig.update_yaxes(gridcolor="#e6e6e6", title="調整後価格")
    return fig


def flow_chart(df: pd.DataFrame, title: str) -> go.Figure:
    x = add_indicators(df).tail(160)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x.index, y=x.CMF20, name="CMF20", line=dict(color="#7b3294")))
    fig.add_hline(y=0, line_dash="dash", line_color="#555", annotation_text="CMF基準 0")
    fig.add_hline(y=.05, line_dash="dot", line_color="#aaa", annotation_text="参考 +0.05")
    fig.add_hline(y=-.05, line_dash="dot", line_color="#aaa", annotation_text="参考 −0.05")
    fig.update_layout(title=title, height=350, paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#111"),
                      margin=dict(l=20,r=20,t=55,b=25), legend=dict(orientation="h"))
    fig.update_yaxes(gridcolor="#e6e6e6", title="CMF20（0が中立の目安）")
    return fig


def volume_lines(df: pd.DataFrame, title: str) -> go.Figure:
    x = add_indicators(df).tail(160)
    avgvol = x.Volume.rolling(20, min_periods=20).mean()
    obv = (x.OBV-x.OBV.iloc[0])/avgvol
    adl = (x.ADL-x.ADL.iloc[0])/avgvol
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x.index, y=obv, name="OBV（累積出来高の変化）", line=dict(color="#d17c00")))
    fig.add_trace(go.Scatter(x=x.index, y=adl, name="A/Dライン（累積売買圧力の変化）", line=dict(color="#167c80")))
    fig.add_hline(y=0, line_dash="dash", line_color="#555", annotation_text="表示期間の開始点 0")
    fig.update_layout(title=title, height=350, paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#111"),
                      margin=dict(l=20,r=20,t=55,b=25), legend=dict(orientation="h"))
    fig.update_yaxes(gridcolor="#e6e6e6", title="20日平均出来高に対する累積変化")
    return fig


def rs_chart(asset: pd.Series, benchmark: pd.Series, title: str, asset_name: str = "セクターETF") -> go.Figure:
    shared = pd.concat([asset.rename("asset"), benchmark.rename("benchmark")], axis=1).dropna().tail(180)
    line = (shared.asset/shared.benchmark)
    line = line/line.iloc[0]*100
    fig = go.Figure(go.Scatter(x=line.index, y=line, name=f"{asset_name}/比較対象 RSライン", line=dict(color="#1769aa", width=2)))
    fig.add_hline(y=100, line_dash="dash", line_color="#555", annotation_text="基準ライン 100")
    fig.update_layout(title=title, height=330, paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#111"),
                      margin=dict(l=20,r=20,t=55,b=25))
    fig.update_yaxes(gridcolor="#e6e6e6", title="RSライン（期間初日=100）")
    return fig


def stock_rs_chart(stock: pd.Series, sector: pd.Series, spy_close: pd.Series, ticker: str) -> go.Figure:
    shared = pd.concat([stock.rename("stock"), sector.rename("sector"), spy_close.rename("SPY")], axis=1).dropna().tail(180)
    rs_sector = shared.stock/shared.sector
    rs_spy = shared.stock/shared.SPY
    rs_sector = rs_sector/rs_sector.iloc[0]*100
    rs_spy = rs_spy/rs_spy.iloc[0]*100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rs_sector.index, y=rs_sector, name=f"{ticker}/セクター", line=dict(color="#1769aa", width=2)))
    fig.add_trace(go.Scatter(x=rs_spy.index, y=rs_spy, name=f"{ticker}/SPY", line=dict(color="#d17c00", width=2)))
    fig.add_hline(y=100, line_dash="dash", line_color="#555", annotation_text="基準ライン 100")
    fig.update_layout(title="個別株の相対強度（RSライン）", height=330, paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color="#111"), margin=dict(l=20,r=20,t=55,b=25), legend=dict(orientation="h"))
    fig.update_yaxes(gridcolor="#e6e6e6", title="RSライン（期間初日=100）")
    return fig


@st.cache_data(ttl=86400, show_spinner=False)
def top_holdings(etf: str, limit: int = 25) -> list[str]:
    try:
        frame = yf.Ticker(etf).funds_data.top_holdings
        if frame is not None and not frame.empty:
            return [str(s).strip().upper() for s in frame.index[:limit] if str(s).strip()]
    except Exception:
        pass
    return []


def stock_rows(tickers: tuple[str, ...], sector: str, sector_df: pd.DataFrame,
               spy_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, str]]:
    data, errors = download_prices(tickers, "5y")
    rows = []
    enhanced = {}
    for t in tickers:
        d = data.get(t)
        if d is None:
            rows.append({"銘柄": t, "状態": "データ不足"})
            continue
        x = add_indicators(d)
        enhanced[t] = x
        shared = pd.concat([x.Close.rename("stock"), sector_df.Close.rename("sector"), spy_df.Close.rename("spy")], axis=1).dropna()
        if len(shared) < 210:
            rows.append({"銘柄": t, "状態": "比較データ不足", "データ最終日": str(d.index[-1].date())})
            continue
        rs_sector = shared.stock/shared.sector
        rs_market = shared.stock/shared.spy
        weekly = weekly_bars(x)
        wi = add_indicators(weekly) if len(weekly) else pd.DataFrame()
        wma = metric_last(weekly.Close.rolling(30, min_periods=30).mean()) if len(weekly) else np.nan
        wma_delta = metric_last(weekly.Close.rolling(30, min_periods=30).mean().diff(4)) if len(weekly) else np.nan
        whigh = metric_last(weekly.High.shift(1).rolling(12, min_periods=12).max()) if len(weekly) else np.nan
        wclose = metric_last(weekly.Close) if len(weekly) else np.nan
        wcloud = metric_last(wi["雲上"]) if len(wi) else np.nan
        wvolratio = metric_last(weekly.Volume)/(metric_last(weekly.Volume.shift(1).rolling(10, min_periods=10).mean())) if len(weekly) else np.nan
        close = metric_last(x.Close); ma20 = metric_last(x.MA20); ma50 = metric_last(x.MA50)
        cloudtop = metric_last(x["雲上"]); cloudbottom = metric_last(x["雲下"]); atr = metric_last(x.ATR14)
        rs20_sector, rs20_market = ret(rs_sector, 20), ret(rs_market, 20)
        checks = [wclose > wma, wma_delta > 0, wclose > whigh, wclose > wcloud, wvolratio >= 1.5]
        stage2 = all(bool(q) for q in checks) if all(np.isfinite(q) for q in [wclose,wma,wma_delta,whigh,wcloud,wvolratio]) else False
        cloud = cloud_label(close, cloudtop, cloudbottom)
        cloud_dist = (cloudtop-close)/atr if np.isfinite(cloudtop) and np.isfinite(atr) and atr > 0 else np.nan
        if stage2 and cloud == "雲の上":
            state = "第2ステージ初期・確認候補"
        elif rs20_sector > 0 and rs20_market > 0 and close >= ma20:
            state = "個別株の改善初期"
        elif rs20_sector > 0:
            state = "セクター内で相対的に強い"
        else:
            state = "候補条件不足"
        rows.append({"銘柄": t, "セクター": sector, "状態": state, "20日対セクターRS(%)": rs20_sector,
                     "20日対SPY RS(%)": rs20_market, "終値": close, "20日線以上": close >= ma20,
                     "50日線以上": close >= ma50, "週足終値": wclose, "30週線": wma,
                     "週足雲": cloud_label(wclose, metric_last(wi["雲上"]) if len(wi) else np.nan,
                                           metric_last(wi["雲下"]) if len(wi) else np.nan),
                     "週足雲上限": wcloud, "雲までATR": cloud_dist, "日足雲": cloud,
                     "週出来高比": wvolratio, "データ最終日": str(x.index[-1].date())})
    table = pd.DataFrame(rows)
    if not table.empty and "20日対セクターRS(%)" in table:
        table = table.sort_values(["20日対セクターRS(%)", "20日対SPY RS(%)"], ascending=False, na_position="last")
    return table, enhanced, errors


with st.sidebar:
    st.header("分析設定")
    lookback = st.selectbox("セクター比較期間", [5, 20, 60], index=1, format_func=lambda n: f"{n}営業日")
    st.caption("状態判定は5日・20日・確定週足を併用します。ここで選ぶ期間は一覧の比較表示だけに使います。")
    st.caption("個別株はETF上位保有銘柄から取得します。より広い銘柄群はTicker,SectorETF形式のCSVで追加できます。")
    holdings_limit = st.slider("ETFから取得する代表銘柄数", 10, 40, 20, 5)
    manual_tickers = st.text_input("個別株を追加（カンマ区切り）", placeholder="例：DNN, CCJ, XOM")
    uploaded_universe = st.file_uploader("銘柄一覧CSV（Ticker,SectorETF）", type=["csv"])
    refresh = st.button("株価を再取得")
    if refresh:
        download_prices.clear()
        top_holdings.clear()
        st.rerun()

with st.spinner("S&P 500と11セクターの価格を取得しています…"):
    market_data, market_errors = download_prices(tuple(["SPY", *SECTORS]), "5y")
if "SPY" not in market_data:
    st.error("SPYの価格を取得できません。時間をおいて再取得してください。")
    st.stop()

spy = add_indicators(market_data["SPY"])
asof = spy.index[-1]
summary, sector_frames = build_summary(market_data)
st.info(f"分析に使った確定日足：{asof.date()}（価格提供元の最新取得日。取引日が未確定の場合は直前の確定足を使用）")
failed_sectors = {k:v for k,v in market_errors.items() if k != "SPY"}
if failed_sectors:
    with st.expander("取得できなかったセクターETF"):
        st.warning("一部のセクター価格を取得できませんでした。全セクターがそろわない日の順位は比較不十分です。")
        for ticker, message in failed_sectors.items():
            st.write(f"{ticker}：{message}")

tab_sector, tab_detail, tab_stocks, tab_chat = st.tabs([
    "① 市場とセクター", "② 指標と週足の壁", "③ セクター内の個別株", "④ ChatGPTに相談"
])

with tab_sector:
    st.subheader("市場全体の現在地")
    spy_w = weekly_bars(spy)
    spy_wma = metric_last(spy_w.Close.rolling(30, min_periods=30).mean()) if len(spy_w) else np.nan
    spy_wdelta = metric_last(spy_w.Close.rolling(30, min_periods=30).mean().diff(4)) if len(spy_w) else np.nan
    spy_drawdown = metric_last((spy.Close/spy.Close.rolling(252, min_periods=1).max()-1)*100)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("SPY 20営業日", f"{ret(spy.Close,20):+.2f}%" if np.isfinite(ret(spy.Close,20)) else "不足")
    c2.metric("SPY 30週線", f"{spy_wma:,.2f}" if np.isfinite(spy_wma) else "不足")
    c3.metric("30週線の4週変化", f"{spy_wdelta:+.2f}" if np.isfinite(spy_wdelta) else "不足")
    c4.metric("252日高値から", f"{spy_drawdown:.2f}%" if np.isfinite(spy_drawdown) else "不足")
    if np.isfinite(spy_wma) and np.isfinite(spy_wdelta):
        if spy_w.Close.iloc[-1] < spy_wma and spy_wdelta < 0:
            st.warning("市場は週足で弱い状態です。セクターの底堅さと改善を分けて確認してください。")
        elif spy_w.Close.iloc[-1] > spy_wma and spy_wdelta > 0:
            st.success("市場は週足で上昇基調です。")
        else:
            st.info("市場の週足は移行中、または条件が混在しています。")
    st.subheader("11セクターの比較")
    st.caption("RSは同じ日付のセクターETFとSPYの価格比です。CMF20・OBV・A/Dは参考表示で、単独で状態を決めません。")
    view = summary.drop(columns=["RSライン"], errors="ignore").copy()
    comparison_col = {5:"5日RS(%)",20:"20日RS(%)",60:"60日RS(%)"}[lookback]
    if comparison_col in view:
        view = view.sort_values(comparison_col, ascending=False, na_position="last")
        st.write(f"**{lookback}営業日RSの上位（表示順）**：" + "、".join(view.ETF.head(3).tolist()))
    compact_cols = ["ETF","セクター","状態","成立数",comparison_col,"市場下落比底堅さ(ポイント)",
                    "日足雲状況","雲までATR","CMF20","CMF20の5日変化",
                    "OBV20変化(平均出来高換算)","OBV20の5日変化",
                    "A/D20変化(平均出来高換算)","A/D20の5日変化","データ最終日"]
    compact_cols = [c for c in compact_cols if c in view.columns]
    if compact_cols:
        st.dataframe(view[compact_cols], hide_index=True, use_container_width=True, column_config={
            "市場下落比底堅さ(ポイント)": st.column_config.NumberColumn(format="%.2f"),
            "雲までATR": st.column_config.NumberColumn(format="%.2f倍"),
            "CMF20": st.column_config.NumberColumn(format="%.3f"),
            "CMF20の5日変化": st.column_config.NumberColumn(format="%.3f"),
            "OBV20変化(平均出来高換算)": st.column_config.NumberColumn(format="%.2f"),
            "OBV20の5日変化": st.column_config.NumberColumn(format="%.2f"),
            "A/D20変化(平均出来高換算)": st.column_config.NumberColumn(format="%.2f"),
            "A/D20の5日変化": st.column_config.NumberColumn(format="%.2f"),
        })
    with st.expander("11セクターの詳細数値（RS・移動平均・週足抵抗）"):
        detail_cols=[c for c in ["ETF","セクター","5日RS(%)","20日RS(%)","60日RS(%)","20日RSの5日改善(ポイント)",
                     "20日株価(%)","SPY20日(%)","週終値","30週線","30週線4週変化","上抜け基準",
                     "週出来高比","週足雲上限","週足雲下限","252日高値から(%)"] if c in view.columns]
        st.dataframe(view[detail_cols],hide_index=True,use_container_width=True)
    st.markdown("**状態の読み方**")
    st.write("**市場より底堅い**は、セクターの20日騰落率がSPYを上回る状態です。セクター自体が上昇しているとは限りません。")
    st.write("**改善初期候補**は、短期RSの改善と20日・50日線の位置など4項目中3項目以上が成立した状態です。週足の第2ステージ確認とは別です。")
    st.write("**第2ステージ初期・週足確認**は、確定週足で30週線の上・30週線の上向き・直前12週高値の上抜け・週足の雲上・週出来高の増加を確認した状態です。")

with tab_detail:
    available = [t for t in SECTORS if t in sector_frames]
    if not available:
        st.warning("比較可能なセクター価格がありません。")
    else:
        chosen = st.selectbox("確認するセクター", available, format_func=lambda t: f"{t}｜{SECTORS[t]}")
        s = sector_frames[chosen]
        shared = pd.concat([s.Close.rename("sector"), spy.Close.rename("spy")], axis=1).dropna()
        st.subheader(f"{chosen}｜{SECTORS[chosen]} の確認")
        selected_row = summary.loc[summary.ETF == chosen].iloc[0]
        st.markdown("**改善を見つける条件**")
        daily_conditions = [
            ("20日RSがプラス", selected_row.get("20日RS(%)", np.nan) > 0),
            ("20日RSが5日前より改善", selected_row.get("20日RSの5日改善(ポイント)", np.nan) > 0),
            ("終値が20日線以上", metric_last(add_indicators(s).Close) >= metric_last(add_indicators(s).MA20)),
            ("終値が50日線以上", metric_last(add_indicators(s).Close) >= metric_last(add_indicators(s).MA50)),
        ]
        for label, ok in daily_conditions:
            st.write(("✅ " if bool(ok) else "○ ")+label+("：成立" if bool(ok) else "：未成立またはデータ不足"))
        st.caption("4条件中3つ以上で改善初期候補です。この数は上昇確率ではなく、週足の第2ステージ判定とも別です。")
        st.plotly_chart(rs_chart(shared.sector, shared.spy, "S&P 500に対する相対強度（RSライン）", chosen), use_container_width=True)
        col1,col2 = st.columns(2)
        with col1:
            st.plotly_chart(price_cloud_chart(s, "日足｜雲・50日線", "日足"), use_container_width=True)
            st.plotly_chart(flow_chart(s, "CMF20｜売買圧力の参考"), use_container_width=True)
        with col2:
            st.plotly_chart(price_cloud_chart(s, "確定週足｜雲・30週線", "週足"), use_container_width=True)
            st.plotly_chart(volume_lines(s, "OBV・A/Dラインの変化"), use_container_width=True)
        x = add_indicators(s)
        close = metric_last(x.Close); top = metric_last(x["雲上"]); bottom = metric_last(x["雲下"]); atr = metric_last(x.ATR14)
        st.markdown("**上値の抵抗を数字で確認**")
        w = weekly_bars(s); wi = add_indicators(w) if len(w) else pd.DataFrame()
        wclose = metric_last(w.Close) if len(w) else np.nan
        wtop = metric_last(wi["雲上"]) if len(wi) else np.nan
        wbottom = metric_last(wi["雲下"]) if len(wi) else np.nan
        wma = metric_last(w.Close.rolling(30, min_periods=30).mean()) if len(w) else np.nan
        wma_change4 = metric_last(w.Close.rolling(30, min_periods=30).mean().diff(4)) if len(w) else np.nan
        wbreak = metric_last(w.High.shift(1).rolling(12, min_periods=12).max()) if len(w) else np.nan
        wvol = metric_last(w.Volume) if len(w) else np.nan
        wvol_avg = metric_last(w.Volume.shift(1).rolling(10, min_periods=10).mean()) if len(w) else np.nan
        wvol_ratio = wvol/wvol_avg if np.isfinite(wvol) and np.isfinite(wvol_avg) and wvol_avg > 0 else np.nan
        st.markdown("**第2ステージ初期の週足条件**")
        weekly_checks = [
            ("確定週終値が30週線より上", wclose, wma, lambda a,b:a>b),
            ("30週線が4週前より上", wma_change4, 0.0, lambda a,b:a>b),
            ("直前12週の高値を上抜け", wclose, wbreak, lambda a,b:a>b),
            ("確定週終値が週足の雲より上", wclose, wtop, lambda a,b:a>b),
            ("週出来高が直前10週平均の1.5倍以上", wvol_ratio, 1.5, lambda a,b:a>=b),
        ]
        for label, current, threshold, test in weekly_checks:
            if not np.isfinite(current) or not np.isfinite(threshold):
                st.write("⚪ "+label+"：データ不足")
            else:
                ok = test(current, threshold)
                st.write(("✅ " if ok else "○ ")+label+f"：{current:.2f}／基準 {threshold:.2f}"+("（成立）" if ok else "（未成立）"))
        if np.isfinite(wclose) and np.isfinite(wtop) and np.isfinite(wbottom):
            st.write(f"週足終値 {wclose:.2f}｜週足の雲：{cloud_label(wclose,wtop,wbottom)}｜雲上限 {wtop:.2f}｜30週線 {wma:.2f}。")
            if wtop > wclose:
                st.warning(f"週足の雲上限まで {wtop-wclose:.2f}（終値比 {(wtop/wclose-1)*100:.2f}%）。上昇確認の前に抵抗を越える必要があります。")
            else:
                st.info("週足の雲は現在値の上にありません。直近高値など別の抵抗も確認してください。")
        if np.isfinite(close) and np.isfinite(top) and np.isfinite(atr) and atr > 0 and top > close:
            st.write(f"日足雲上限まで {(top-close):.2f}、ATR14換算 {(top-close)/atr:.2f}倍です。")
        st.caption("雲は日足・週足それぞれ26本先行表示される一目均衡表の雲を、通常のチャートと同じ位置関係で照合しています。週足は確定週のみを判定に使います。")
        st.markdown("**指標の意味と注意点**")
        st.write("CMF20：直近20営業日の出来高と終値位置から、買い・売り圧力の傾向を計算します。0が中立の目安です。")
        st.write("OBV：終値が前日より上がった日は出来高を加え、下がった日は差し引きます。A/D：その日の高値・安値の中で終値がどこにあるかを出来高と合わせます。どちらも累積値の絶対水準より、線の向きや価格との食い違いを見ます。")
        st.write("RSライン：セクターETFの価格をSPYの価格で割り、表示期間の初日を100にそろえています。100より上は期間初日より相対的に強く、線が上向けば相対強度が改善しています。")

screened_stocks = pd.DataFrame()
screened_stock_sector = None
with tab_stocks:
    sectors_ok = summary[summary["ETF"].isin(sector_frames)] if not summary.empty else pd.DataFrame()
    if sectors_ok.empty:
        st.warning("セクターが取得できていないため個別株を選べません。")
    else:
        preferred = sectors_ok[sectors_ok["状態"].isin(["改善初期候補", "第2ステージ初期・週足確認"])]
        if preferred.empty:
            st.info("現在、第2ステージ初期または改善初期と判定できるセクターはありません。市場より底堅いだけのセクターは個別株調査に進めません。")
        else:
            options = preferred.ETF.tolist()
            chosen = st.selectbox("個別株を探すセクター", options, format_func=lambda t: f"{t}｜{SECTORS[t]}")
            screened_stock_sector = chosen
            with st.spinner(f"{chosen}のETF構成銘柄を取得しています…"):
                holding_list = top_holdings(chosen, holdings_limit)
            manual = [x.strip().upper() for x in manual_tickers.replace(";", ",").split(",") if x.strip()]
            csv_tickers: list[str] = []
            if uploaded_universe is not None:
                try:
                    universe = pd.read_csv(uploaded_universe)
                    if not {"Ticker", "SectorETF"}.issubset(universe.columns):
                        st.error("CSVにはTicker列とSectorETF列が必要です。サンプルをダウンロードして列名を確認してください。")
                    else:
                        csv_tickers = (universe.loc[universe.SectorETF.astype(str).str.upper()==chosen, "Ticker"]
                                       .dropna().astype(str).str.strip().str.upper().tolist())
                except Exception as exc:
                    st.error(f"銘柄CSVを読み込めませんでした：{exc}")
            sample = pd.DataFrame({"Ticker":["XOM","CVX","COP"],"SectorETF":["XLE","XLE","XLE"]})
            st.download_button("銘柄CSVの入力例", sample.to_csv(index=False).encode("utf-8-sig"),
                               "candidate_tickers_template.csv", "text/csv")
            tickers = tuple(dict.fromkeys([*holding_list, *csv_tickers, *manual]))
            if not tickers:
                st.warning("ETF上位構成銘柄を自動取得できませんでした。左欄に銘柄コードを入力してください。")
            else:
                st.caption(f"対象銘柄：ETF上位構成銘柄 {len(holding_list)}件＋CSV {len(csv_tickers)}件＋手入力 {len(manual)}件。ETF上位保有銘柄だけでは全銘柄を網羅しません。手入力した銘柄の所属セクターは自動確認しません。")
                with st.spinner(f"{len(tickers)}銘柄の価格を比較しています…"):
                    stocks, stock_frames, stock_errors = stock_rows(tickers, chosen, sector_frames[chosen], spy)
                    screened_stocks = stocks.copy()
                if not stocks.empty:
                    st.dataframe(stocks, hide_index=True, use_container_width=True)
                    stock_choices = [t for t in tickers if t in stock_frames]
                    if stock_choices:
                        pick = st.selectbox("詳しく見る銘柄", stock_choices)
                        d = stock_frames[pick]
                        st.plotly_chart(stock_rs_chart(d.Close, sector_frames[chosen].Close, spy.Close, pick), use_container_width=True)
                        st.plotly_chart(price_cloud_chart(d, f"{pick}｜日足の雲と50日線", "日足"), use_container_width=True)
                        st.plotly_chart(price_cloud_chart(d, f"{pick}｜確定週足の雲と30週線", "週足"), use_container_width=True)
                        row = stocks.loc[stocks.銘柄 == pick].iloc[0]
                        st.write(f"状態：**{row.状態}**｜20日RS（対{chosen}）：{row['20日対セクターRS(%)']:+.2f}%｜20日RS（対SPY）：{row['20日対SPY RS(%)']:+.2f}%｜日足雲：{row['日足雲']}｜週足雲：{row['週足雲']}")
                if stock_errors:
                    with st.expander("価格を取得できなかった銘柄"):
                        for ticker, message in stock_errors.items():
                            st.write(f"{ticker}：{message}")
                if not holding_list:
                    st.info("自動構成銘柄取得に失敗した場合は、左の入力欄に比較したい銘柄を入力してください。")

with tab_chat:
    st.subheader("ChatGPTに渡す相談文をまとめる")
    st.write("現在表示している市場・セクター情報を、まとめてコピーできる文章にします。コピーした文章をChatGPTに貼り付けて相談してください。")
    valid_sectors = [t for t in SECTORS if t in sector_frames]
    if not valid_sectors:
        st.warning("セクター価格を取得できないため、相談文を作成できません。")
    else:
        suggested = summary.loc[summary["状態"].isin(["改善初期候補", "第2ステージ初期・週足確認"]), "ETF"].tolist()
        default_sector = screened_stock_sector if screened_stock_sector in valid_sectors else (suggested[0] if suggested else valid_sectors[0])
        chat_sector = st.selectbox(
            "相談するセクター", valid_sectors, index=valid_sectors.index(default_sector),
            format_func=lambda t: f"{t}｜{SECTORS[t]}", key="chat_sector"
        )

        chat_candidates = (screened_stocks[screened_stocks["セクター"] == chat_sector]
                           if not screened_stocks.empty and "セクター" in screened_stocks else pd.DataFrame())
        if not chat_candidates.empty:
            options = ["指定しない", *chat_candidates["銘柄"].dropna().astype(str).tolist()]
            chat_stock = st.selectbox("個別株（任意）", options, key="chat_stock")
        else:
            chat_stock = st.text_input("個別株コード（任意）", placeholder="例：DNN", key="chat_stock_text").strip().upper()
            if chat_stock:
                st.caption("この銘柄は個別株画面で未比較のため、価格データは相談文に含まれません。③で銘柄を比較すると数値も含められます。")

        def fmt_report(value: Any, digits: int = 2, suffix: str = "", signed: bool = True) -> str:
            try:
                number = float(value)
                if not np.isfinite(number):
                    return "データ不足"
                return f"{number:+.{digits}f}{suffix}" if signed else f"{number:.{digits}f}{suffix}"
            except (TypeError, ValueError):
                return "データ不足"

        spy_weekly = weekly_bars(spy)
        spy_ma30 = metric_last(spy_weekly.Close.rolling(30, min_periods=30).mean()) if len(spy_weekly) else np.nan
        spy_ma30_delta = metric_last(spy_weekly.Close.rolling(30, min_periods=30).mean().diff(4)) if len(spy_weekly) else np.nan
        spy_dd = metric_last((spy.Close / spy.Close.rolling(252, min_periods=1).max() - 1) * 100)
        sector_row = summary.loc[summary.ETF == chat_sector].iloc[0]

        sector_lines = []
        for _, r in summary.iterrows():
            sector_lines.append(
                f"{r.get('ETF','')} {r.get('セクター','')}｜状態 {r.get('状態','不明')}｜"
                f"RS 5日 {fmt_report(r.get('5日RS(%)'),suffix='%')}／20日 {fmt_report(r.get('20日RS(%)'),suffix='%')}／60日 {fmt_report(r.get('60日RS(%)'),suffix='%')}｜"
                f"20日RSの5日改善 {fmt_report(r.get('20日RSの5日改善(ポイント)'))}ポイント｜"
                f"20日騰落 {fmt_report(r.get('20日株価(%)'), suffix='%')}｜"
                f"SPYとの差 {fmt_report(r.get('市場下落比底堅さ(ポイント)'))}ポイント｜"
                f"CMF20 {fmt_report(r.get('CMF20'),3)}（5日差 {fmt_report(r.get('CMF20の5日変化'),3)}）｜"
                f"OBV20変化 {fmt_report(r.get('OBV20変化(平均出来高換算)'))}（5日差 {fmt_report(r.get('OBV20の5日変化'))}）｜"
                f"A/D20変化 {fmt_report(r.get('A/D20変化(平均出来高換算)'))}（5日差 {fmt_report(r.get('A/D20の5日変化'))}）｜"
                f"週終値/30週線 {fmt_report(r.get('週終値'),signed=False)}/{fmt_report(r.get('30週線'),signed=False)}｜30週線4週変化 {fmt_report(r.get('30週線4週変化'))}｜"
                f"直前12週高値 {fmt_report(r.get('上抜け基準'),signed=False)}｜週出来高比 {fmt_report(r.get('週出来高比'))}倍｜"
                f"週足雲上限 {fmt_report(r.get('週足雲上限'),signed=False)}｜日足雲 {r.get('日足雲状況','不明')}（距離 {fmt_report(r.get('雲までATR'))} ATR）｜"
                f"データ最終日 {r.get('データ最終日','不明')}"
            )

        sector_detail = "\n".join([
            f"セクター：{chat_sector}（{SECTORS[chat_sector]}）／状態 {sector_row.get('状態','不明')}／改善初期チェック {sector_row.get('成立数','不明')}",
            f"20日騰落 {fmt_report(sector_row.get('20日株価(%)'),suffix='%')}／SPY {fmt_report(sector_row.get('SPY20日(%)'),suffix='%')}／市場下落比の底堅さ {fmt_report(sector_row.get('市場下落比底堅さ(ポイント)'))}ポイント",
            f"RS 5日 {fmt_report(sector_row.get('5日RS(%)'),suffix='%')}／20日 {fmt_report(sector_row.get('20日RS(%)'),suffix='%')}／60日 {fmt_report(sector_row.get('60日RS(%)'),suffix='%')}／20日RSの5日改善 {fmt_report(sector_row.get('20日RSの5日改善(ポイント)'))}ポイント",
            f"週終値 {fmt_report(sector_row.get('週終値'),signed=False)}／30週線 {fmt_report(sector_row.get('30週線'),signed=False)}／30週線4週変化 {fmt_report(sector_row.get('30週線4週変化'))}／直前12週高値 {fmt_report(sector_row.get('上抜け基準'),signed=False)}",
            f"週出来高比 {fmt_report(sector_row.get('週出来高比'))}倍／週足雲上限 {fmt_report(sector_row.get('週足雲上限'),signed=False)}／日足雲 {sector_row.get('日足雲状況','不明')}／雲まで {fmt_report(sector_row.get('雲までATR'))} ATR",
            f"CMF20 {fmt_report(sector_row.get('CMF20'),3)}（5日変化 {fmt_report(sector_row.get('CMF20の5日変化'),3)}）／OBV20変化 {fmt_report(sector_row.get('OBV20変化(平均出来高換算)'))}（5日変化 {fmt_report(sector_row.get('OBV20の5日変化'))}）／A/D20変化 {fmt_report(sector_row.get('A/D20変化(平均出来高換算)'))}（5日変化 {fmt_report(sector_row.get('A/D20の5日変化'))}）",
            f"セクターデータ最終日 {sector_row.get('データ最終日','不明')}"
        ])

        stock_detail = "個別株：指定なし"
        if chat_stock and chat_stock != "指定しない":
            if not chat_candidates.empty and chat_stock in chat_candidates["銘柄"].values:
                sr = chat_candidates.loc[chat_candidates.銘柄 == chat_stock].iloc[0]
                stock_detail = "\n".join([
                    f"個別株 {chat_stock}｜状態 {sr.get('状態','不明')}｜20日RS 対セクター {fmt_report(sr.get('20日対セクターRS(%)'),suffix='%')}／対SPY {fmt_report(sr.get('20日対SPY RS(%)'),suffix='%')}",
                    f"終値 {fmt_report(sr.get('終値'),signed=False)}｜20日線以上 {sr.get('20日線以上','不明')}｜50日線以上 {sr.get('50日線以上','不明')}",
                    f"週終値 {fmt_report(sr.get('週足終値'),signed=False)}｜30週線 {fmt_report(sr.get('30週線'),signed=False)}｜週足雲 {sr.get('週足雲','不明')}（上限 {fmt_report(sr.get('週足雲上限'),signed=False)}）｜日足雲 {sr.get('日足雲','不明')}｜雲まで {fmt_report(sr.get('雲までATR'))} ATR｜週出来高比 {fmt_report(sr.get('週出来高比'))}倍｜最終日 {sr.get('データ最終日','不明')}"
                ])
            else:
                stock_detail = f"個別株コード {chat_stock}（この画面では価格指標未取得）"

        report = "\n".join([
            "【米国市場・セクター改善の相談】",
            f"確定日足の最終日：{asof.date()}",
            f"市場 SPY｜20日 {fmt_report(ret(spy.Close,20),suffix='%')}｜30週線 {fmt_report(spy_ma30,signed=False)}｜30週線4週変化 {fmt_report(spy_ma30_delta)}｜252日高値から {fmt_report(spy_dd,suffix='%')}",
            "【11セクターの状況】", *sector_lines,
            "【選択セクターの詳細】", sector_detail, stock_detail,
            "【ChatGPTへのお願い】",
            "このデータだけを使い、初心者向けに、音声で話すような自然な日本語で説明してください。最初に結論を短く述べてください。",
            "市場全体、セクターの改善状況、RSライン・CMF20・OBV・A/Dの見方、週足の雲や高値など頭上の抵抗、第2ステージ初期と判断できるか、未成立の条件の順に説明してください。",
            "事実と解釈を分け、専門用語は短く言い換えてください。データ不足や矛盾は明記し、推測で埋めず、売買を断定したり上昇を保証したりしないでください。"
        ])
        st.success("相談文を作成しました。下の枠の右上にあるコピーアイコンを押してください。")
        st.code(report, language=None)
        st.info("コピーした文章をChatGPTに貼り付けてください。音声で説明を聞く場合は、ChatGPTの音声会話を開始してください。")

st.divider()
with st.expander("判定ルールの一覧"):
    st.write("改善初期候補：①20日RSがプラス、②20日RSの5営業日前からの変化がプラス、③終値が20日線以上、④終値が50日線以上、のうち3項目以上。短期的な監視用で、第2ステージ確認とは区別します。")
    st.write("第2ステージ初期・週足確認：確定週終値が30週線より上、30週線が4週前より上、週終値が直前12週高値を上抜け、週終値が週足雲より上、上抜け週の出来高が直前10週平均の1.5倍以上。")
    st.write("データ不足は条件成立と見なしません。週足は金曜日が終わるまで未確定として除外します。基準は画面で読める固定条件で、将来の上昇確率や利益を保証するものではありません。")
    st.write("この画面の出来高指標はセクターETFまたは個別株の売買を推定する補助情報です。実際にどの投資家が売買したか、資金が必ず流入したかを示すものではありません。")
