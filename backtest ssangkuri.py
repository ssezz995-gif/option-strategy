"""
쌍끌이 수급 백테스트 시스템
- KRX 수급 데이터 기반
- 종가베팅 / 장중 진입 비교
- ATR 기반 가변 청산 vs 고정 % 청산
- 시총별 성과 분석
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import pytz
import warnings
warnings.filterwarnings('ignore')

# pykrx 로드
_stock = None
for _attempt in range(3):
    try:
        from pykrx import stock as _stock
        break
    except Exception as _e:
        if _attempt == 2:
            st.error(f"❌ KRX 서버 연결 실패: {_e}")
            st.stop()
        time.sleep(2)
stock = _stock

# ──────────────────────────────────────────────
# 페이지 설정
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="쌍끌이 백테스트",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #0d1117; color: #e6edf3; }
    .stApp { background-color: #0d1117; }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .win-rate { color: #3fb950; font-size: 2rem; font-weight: 700; }
    .loss-rate { color: #f85149; font-size: 2rem; font-weight: 700; }
    .neutral { color: #e6edf3; font-size: 2rem; font-weight: 700; }
    .label { color: #8b949e; font-size: 0.8rem; margin-bottom: 4px; }
    section[data-testid="stSidebar"] { background-color: #161b22; }
    .stButton > button {
        background: linear-gradient(135deg, #238636, #2ea043);
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        width: 100%;
        padding: 12px;
    }
    div[data-testid="stDataFrame"] { border: 1px solid #30363d; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("📈 쌍끌이 수급 백테스트")
st.caption("KRX 수급 데이터 기반 · 2023~2024 전종목 시뮬레이션")

# ──────────────────────────────────────────────
# 유틸 함수
# ──────────────────────────────────────────────
def get_trading_days(start_str: str, end_str: str) -> list:
    """두 날짜 사이의 거래일 리스트 반환"""
    days = []
    start = datetime.strptime(start_str, '%Y%m%d')
    end   = datetime.strptime(end_str,   '%Y%m%d')
    cur   = start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur.strftime('%Y%m%d'))
        cur += timedelta(days=1)
    return days

def calc_atr(df_ohlcv: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR 계산"""
    high  = df_ohlcv['고가']
    low   = df_ohlcv['저가']
    close = df_ohlcv['종가']
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI 계산"""
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

@st.cache_data(ttl=3600, show_spinner=False)
def get_market_cap_map(date_str: str) -> dict:
    cap = {}
    for mkt in ['KOSPI', 'KOSDAQ']:
        try:
            df = stock.get_market_cap_by_ticker(date_str, market=mkt)
            cap.update(df['시가총액'].to_dict())
        except:
            pass
    return cap

@st.cache_data(ttl=3600, show_spinner=False)
def get_supply_day(day_str: str, market: str) -> dict:
    """특정 날짜의 수급 데이터"""
    result = {}
    try:
        df_f = stock.get_market_net_purchases_of_equities_by_ticker(day_str, day_str, market, '외국인')
        df_i = stock.get_market_net_purchases_of_equities_by_ticker(day_str, day_str, market, '기관합계')
        df_p = stock.get_market_net_purchases_of_equities_by_ticker(day_str, day_str, market, '개인')
        if df_f.empty:
            return result
        merged = pd.DataFrame({
            '종목명':   df_f['종목명'],
            '외국인':   df_f['순매수거래대금'],
            '기관합계': df_i['순매수거래대금'],
            '개인':     df_p['순매수거래대금'],
        })
        result = merged.to_dict('index')
    except:
        pass
    return result

@st.cache_data(ttl=7200, show_spinner=False)
def get_ohlcv_range(ticker: str, start_str: str, end_str: str) -> pd.DataFrame:
    try:
        df = stock.get_market_ohlcv(start_str, end_str, ticker)
        return df
    except:
        return pd.DataFrame()

# ──────────────────────────────────────────────
# 백테스트 핵심 엔진
# ──────────────────────────────────────────────
def run_backtest(
    signal_days: list,          # 신호 발생일 리스트 [(날짜str, 티커, 종목명, 외인금액, 기관금액, 시총)]
    mode: str,                   # 'jongbe' or 'jangjoong'
    exit_mode: str,              # 'atr' or 'fixed'
    atr_profit_mult: float,
    atr_loss_mult: float,
    fixed_profit_pct: float,
    fixed_loss_pct: float,
    ohlcv_cache: dict,
    price_filter_pct: float = 5.0,   # 이격도 % 초과 시 제외
    rsi_cap: float = 70.0,
    vol_surge_min: float = 1.3,      # 최소 거래량 비율
    min_cap: int = 0,                # 최소 시총 (억)
    max_cap: int = 9999999,          # 최대 시총 (억)
) -> pd.DataFrame:

    trades = []

    for (sig_date, ticker, name, f_amt, i_amt, cap_억) in signal_days:

        # 시총 필터
        if not (min_cap <= cap_억 <= max_cap):
            continue

        df = ohlcv_cache.get(ticker)
        if df is None or df.empty or len(df) < 30:
            continue

        df = df.copy()
        df.index = pd.to_datetime(df.index)
        sig_dt = pd.to_datetime(sig_date)

        # 신호일 데이터 확인
        if sig_dt not in df.index:
            continue

        sig_idx = df.index.get_loc(sig_dt)

        # 다음 거래일 (진입일)
        if sig_idx + 1 >= len(df):
            continue
        entry_dt = df.index[sig_idx + 1]

        # ── 진입가 결정 ──
        if mode == 'jongbe':
            # 종가베팅: 신호일 종가로 진입 (장 마감 직전 매수 가정)
            entry_price = df.loc[sig_dt, 'closing_price'] if 'closing_price' in df.columns else df.loc[sig_dt, '종가']
            entry_day_df = df.loc[entry_dt]  # 익일 = 청산 가능일
        else:
            # 장중: 익일 시가 진입
            entry_price = df.loc[entry_dt, '시가'] if '시가' in df.columns else df.loc[entry_dt, '시가']
            entry_day_df = df.loc[entry_dt]

        if entry_price <= 0:
            continue

        # ── 이격도 / RSI / 거래량 필터 ──
        if sig_idx < 20:
            continue

        ma20 = df['종가'].iloc[sig_idx - 19: sig_idx + 1].mean()
        disparity = (df.loc[sig_dt, '종가'] / ma20 - 1) * 100
        if disparity > price_filter_pct:
            continue  # 이미 너무 뜬 종목 제외

        rsi_val = calc_rsi(df['종가']).iloc[sig_idx]
        if pd.notna(rsi_val) and rsi_val > rsi_cap:
            continue  # 과열 제외

        avg_vol_7 = df['거래량'].iloc[max(0, sig_idx - 7): sig_idx].mean()
        sig_vol   = df['거래량'].iloc[sig_idx]
        if avg_vol_7 > 0 and (sig_vol / avg_vol_7) < vol_surge_min:
            continue  # 거래량 미폭발 제외

        # ── ATR 계산 (신호일 기준 14일) ──
        atr_series = calc_atr(df)
        atr_val = atr_series.iloc[sig_idx]
        if pd.isna(atr_val) or atr_val <= 0:
            atr_val = entry_price * 0.02  # fallback: 2%

        # ── 목표가 / 손절가 설정 ──
        if exit_mode == 'atr':
            target_price = entry_price + atr_val * atr_profit_mult
            stop_price   = entry_price - atr_val * atr_loss_mult
        else:
            target_price = entry_price * (1 + fixed_profit_pct / 100)
            stop_price   = entry_price * (1 - fixed_loss_pct  / 100)

        # ── 청산 시뮬레이션 ──
        # 종가베팅: 익일 시초가~3거래일 이내 청산
        # 장중: 당일 or 익일 청산
        max_hold = 3 if mode == 'jongbe' else 2
        exit_price  = None
        exit_date   = None
        exit_reason = None

        future_slice = df.iloc[sig_idx + 1: sig_idx + 1 + max_hold]
        for i, (date, row) in enumerate(future_slice.iterrows()):
            high_p  = row['고가']
            low_p   = row['저가']
            open_p  = row['시가']
            close_p = row['종가']

            if i == 0 and mode == 'jongbe':
                # 종가베팅 → 익일 시초가 갭 확인
                if open_p >= target_price:
                    exit_price  = open_p
                    exit_date   = date
                    exit_reason = '갭상승익절'
                    break
                if open_p <= stop_price:
                    exit_price  = open_p
                    exit_date   = date
                    exit_reason = '갭하락손절'
                    break

            # 당일 고가/저가로 목표가/손절가 도달 체크
            if low_p <= stop_price:
                exit_price  = stop_price
                exit_date   = date
                exit_reason = '손절'
                # 단 고가도 먼저 찍었으면 익절 우선 (보수적으로 손절 우선 처리)
                break
            if high_p >= target_price:
                exit_price  = target_price
                exit_date   = date
                exit_reason = '익절'
                break

            # 보유기간 초과 → 종가 청산
            if i == max_hold - 1:
                exit_price  = close_p
                exit_date   = date
                exit_reason = '기간청산'

        if exit_price is None or exit_price <= 0:
            continue

        ret_pct = (exit_price - entry_price) / entry_price * 100

        trades.append({
            '신호일':    sig_date,
            '진입일':    entry_dt.strftime('%Y%m%d'),
            '청산일':    exit_date.strftime('%Y%m%d') if hasattr(exit_date, 'strftime') else str(exit_date)[:8],
            '티커':      ticker,
            '종목명':    name,
            '시총(억)':  cap_억,
            '진입가':    round(entry_price),
            '목표가':    round(target_price),
            '손절가':    round(stop_price),
            '청산가':    round(exit_price),
            '수익률(%)': round(ret_pct, 2),
            '청산사유':  exit_reason,
            '외인(억)':  round(f_amt / 1e8, 1),
            '기관(억)':  round(i_amt / 1e8, 1),
            'ATR':       round(atr_val),
            '이격도(%)': round(disparity, 2),
            'RSI':       round(rsi_val, 1) if pd.notna(rsi_val) else None,
        })

    return pd.DataFrame(trades)

def calc_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    rets = df['수익률(%)']
    wins = df[rets > 0]
    loss = df[rets <= 0]
    total = len(df)
    win_rate = len(wins) / total * 100 if total > 0 else 0
    avg_win  = wins['수익률(%)'].mean() if not wins.empty else 0
    avg_loss = loss['수익률(%)'].mean() if not loss.empty else 0
    pf       = abs(avg_win / avg_loss) * (win_rate / (100 - win_rate)) if avg_loss != 0 and win_rate < 100 else 999
    avg_ret  = rets.mean()
    total_ret = rets.sum()
    max_dd   = (rets.cumsum() - rets.cumsum().cummax()).min()
    return {
        '총 거래수':    total,
        '승률(%)':     round(win_rate, 1),
        '평균수익률(%)': round(avg_ret, 2),
        '평균익절(%)':  round(avg_win, 2),
        '평균손절(%)':  round(avg_loss, 2),
        '손익비(PF)':   round(pf, 2),
        '누적수익률(%)': round(total_ret, 2),
        '최대낙폭(%)':  round(max_dd, 2),
    }

# ──────────────────────────────────────────────
# 사이드바
# ──────────────────────────────────────────────
st.sidebar.header("⚙️ 백테스트 설정")

col_s1, col_s2 = st.sidebar.columns(2)
with col_s1:
    start_date = st.date_input("시작일", datetime(2023, 1, 2))
with col_s2:
    end_date   = st.date_input("종료일", datetime(2024, 12, 31))

market_choice = st.sidebar.selectbox("시장", ["KOSPI", "KOSDAQ", "KOSPI+KOSDAQ"])

st.sidebar.markdown("---")
st.sidebar.subheader("📡 수급 신호 조건")

min_foreign_억 = st.sidebar.number_input("외국인 최소 순매수 (억원)", value=30, step=10, min_value=0)
min_inst_억    = st.sidebar.number_input("기관 최소 순매수 (억원)",   value=20, step=10, min_value=0)
require_personal_sell = st.sidebar.checkbox("개인 순매도 조건 포함", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 진입 필터")

price_filter = st.sidebar.slider("최대 이격도 (20일선 대비 %)", 1.0, 15.0, 5.0, 0.5)
rsi_cap      = st.sidebar.slider("최대 RSI", 50, 85, 70, 1)
vol_surge    = st.sidebar.slider("최소 거래량 배율 (7일 평균 대비)", 1.0, 5.0, 1.3, 0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("🏦 시총 필터 (억원)")
cap_min = st.sidebar.number_input("최소 시총 (억원)", value=0, step=500)
cap_max = st.sidebar.number_input("최대 시총 (억원)", value=9999999, step=10000)

st.sidebar.markdown("---")
st.sidebar.subheader("💰 청산 방식")

exit_mode = st.sidebar.radio("청산 방식", ["ATR 기반 (권장)", "고정 % (비교용)"])

if "ATR" in exit_mode:
    atr_profit = st.sidebar.slider("익절 ATR 배수", 0.5, 5.0, 2.0, 0.5)
    atr_loss   = st.sidebar.slider("손절 ATR 배수", 0.5, 3.0, 1.0, 0.5)
    fixed_profit = fixed_loss = 0.0
else:
    fixed_profit = st.sidebar.slider("익절 %", 1.0, 10.0, 3.0, 0.5)
    fixed_loss   = st.sidebar.slider("손절 %", 0.5, 5.0,  2.0, 0.5)
    atr_profit = atr_loss = 0.0

st.sidebar.markdown("---")
max_tickers = st.sidebar.slider("테스트할 최대 종목 수 (속도 조절)", 50, 500, 150, 50)
st.sidebar.caption("💡 종목 수가 많을수록 시간이 오래 걸립니다 (종목당 ~0.3초)")

run_btn = st.sidebar.button("🚀 백테스트 실행", type="primary")

# ──────────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────────
if run_btn:
    s_str = start_date.strftime('%Y%m%d')
    e_str = end_date.strftime('%Y%m%d')
    markets = ['KOSPI', 'KOSDAQ'] if 'KOSPI+KOSDAQ' in market_choice else [market_choice]

    st.markdown("---")
    progress_bar = st.progress(0)
    status_txt   = st.empty()

    # ── 1. 거래일 리스트 ──
    all_days = get_trading_days(s_str, e_str)
    st.info(f"📅 분석 기간: {s_str} ~ {e_str} | 총 거래일: {len(all_days)}일")

    # ── 2. 수급 신호 수집 ──
    status_txt.write("📡 수급 신호 수집 중...")
    signal_list = []  # [(날짜, 티커, 종목명, 외인금액, 기관금액)]

    # 마지막 거래일의 시총 맵
    cap_map = get_market_cap_map(e_str)

    total_days = len(all_days)
    for di, day_str in enumerate(all_days):
        progress_bar.progress(int(di / total_days * 40))
        for mkt in markets:
            data = get_supply_day(day_str, mkt)
            if not data:
                continue
            for ticker, row in data.items():
                f_amt = row.get('외국인', 0)
                i_amt = row.get('기관합계', 0)
                p_amt = row.get('개인', 0)
                name  = row.get('종목명', ticker)
                cap_raw = cap_map.get(ticker, 0)
                cap_억 = cap_raw // 100_000_000

                # 수급 필터
                if f_amt < min_foreign_억 * 1e8:
                    continue
                if i_amt < min_inst_억 * 1e8:
                    continue
                if require_personal_sell and p_amt >= 0:
                    continue

                signal_list.append((day_str, ticker, name, f_amt, i_amt, cap_억))

        time.sleep(0.05)  # KRX 과부하 방지

    st.success(f"✅ 총 {len(signal_list)}개 수급 신호 수집 완료")

    # ── 3. OHLCV 캐시 수집 ──
    unique_tickers = list(set([s[1] for s in signal_list]))[:max_tickers]
    status_txt.write(f"📊 {len(unique_tickers)}개 종목 가격 데이터 수집 중...")

    # 백테스트 버퍼용 시작일 (신호보다 40일 이전부터)
    buf_start = (datetime.strptime(s_str, '%Y%m%d') - timedelta(days=60)).strftime('%Y%m%d')
    buf_end   = (datetime.strptime(e_str, '%Y%m%d') + timedelta(days=10)).strftime('%Y%m%d')

    ohlcv_cache = {}
    for ti, ticker in enumerate(unique_tickers):
        progress_bar.progress(40 + int(ti / len(unique_tickers) * 40))
        df = get_ohlcv_range(ticker, buf_start, buf_end)
        if not df.empty:
            ohlcv_cache[ticker] = df
        time.sleep(0.08)

    status_txt.write("⚙️ 백테스트 시뮬레이션 실행 중...")

    # 시총 필터 적용한 신호만
    filtered_signals = [s for s in signal_list if s[1] in ohlcv_cache]

    # ── 4. 종가베팅 백테스트 ──
    progress_bar.progress(82)
    df_jongbe = run_backtest(
        signal_days     = filtered_signals,
        mode            = 'jongbe',
        exit_mode       = 'atr' if 'ATR' in exit_mode else 'fixed',
        atr_profit_mult = atr_profit,
        atr_loss_mult   = atr_loss,
        fixed_profit_pct= fixed_profit,
        fixed_loss_pct  = fixed_loss,
        ohlcv_cache     = ohlcv_cache,
        price_filter_pct= price_filter,
        rsi_cap         = rsi_cap,
        vol_surge_min   = vol_surge,
        min_cap         = cap_min,
        max_cap         = cap_max,
    )

    # ── 5. 장중 백테스트 ──
    progress_bar.progress(91)
    df_jangjoong = run_backtest(
        signal_days     = filtered_signals,
        mode            = 'jangjoong',
        exit_mode       = 'atr' if 'ATR' in exit_mode else 'fixed',
        atr_profit_mult = atr_profit,
        atr_loss_mult   = atr_loss,
        fixed_profit_pct= fixed_profit,
        fixed_loss_pct  = fixed_loss,
        ohlcv_cache     = ohlcv_cache,
        price_filter_pct= price_filter,
        rsi_cap         = rsi_cap,
        vol_surge_min   = vol_surge,
        min_cap         = cap_min,
        max_cap         = cap_max,
    )

    progress_bar.progress(100)
    status_txt.empty()

    st.session_state['df_jongbe']    = df_jongbe
    st.session_state['df_jangjoong'] = df_jangjoong

# ──────────────────────────────────────────────
# 결과 출력
# ──────────────────────────────────────────────
if 'df_jongbe' in st.session_state:
    df_j = st.session_state['df_jongbe']
    df_z = st.session_state['df_jangjoong']

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 종합 비교", "🌙 종가베팅 상세", "⚡ 장중매수 상세", "🏦 시총별 분석"
    ])

    # ── 탭1: 종합 비교 ──
    with tab1:
        st.markdown("### 📊 종가베팅 vs 장중매수 성과 비교")

        stats_j = calc_stats(df_j)
        stats_z = calc_stats(df_z)

        col1, col2 = st.columns(2)

        def render_stats(stats, label, col):
            with col:
                st.markdown(f"#### {label}")
                if not stats:
                    st.warning("거래 없음")
                    return
                m1, m2 = st.columns(2)
                win_color = "win-rate" if stats['승률(%)'] >= 55 else ("loss-rate" if stats['승률(%)'] < 45 else "neutral")
                pf_color  = "win-rate" if stats['손익비(PF)'] >= 1.5 else ("loss-rate" if stats['손익비(PF)'] < 1.0 else "neutral")
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="label">승률</div>
                        <div class="{win_color}">{stats['승률(%)']:.1f}%</div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="label">손익비 (PF)</div>
                        <div class="{pf_color}">{stats['손익비(PF)']:.2f}</div>
                    </div>""", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                for k, v in stats.items():
                    if k not in ['승률(%)', '손익비(PF)']:
                        st.metric(k, v)

        render_stats(stats_j, "🌙 종가베팅", col1)
        render_stats(stats_z, "⚡ 장중매수 (익일 시가)", col2)

        # 청산 사유 분포
        st.markdown("---")
        st.markdown("#### 청산 사유 분포")
        cj1, cj2 = st.columns(2)
        if not df_j.empty:
            with cj1:
                st.write("**종가베팅**")
                st.dataframe(df_j['청산사유'].value_counts().reset_index().rename(
                    columns={'index':'사유','청산사유':'건수'}), use_container_width=True)
        if not df_z.empty:
            with cj2:
                st.write("**장중매수**")
                st.dataframe(df_z['청산사유'].value_counts().reset_index().rename(
                    columns={'index':'사유','청산사유':'건수'}), use_container_width=True)

    # ── 탭2: 종가베팅 상세 ──
    with tab2:
        st.markdown("### 🌙 종가베팅 전체 거래 내역")
        if df_j.empty:
            st.warning("조건에 맞는 거래가 없습니다. 수급 조건이나 필터를 완화해 보세요.")
        else:
            st.success(f"총 {len(df_j)}건 · 평균 수익률: {df_j['수익률(%)'].mean():.2f}%")

            def color_ret(val):
                if isinstance(val, (int, float)):
                    if val > 0:  return 'color: #3fb950'
                    if val < 0:  return 'color: #f85149'
                return ''

            st.dataframe(
                df_j.sort_values('수익률(%)', ascending=False)
                    .style.map(color_ret, subset=['수익률(%)'])
                    .format({'수익률(%)': '{:+.2f}%', '진입가': '{:,}', '목표가': '{:,}',
                             '손절가': '{:,}', '청산가': '{:,}', '시총(억)': '{:,}',
                             '외인(억)': '{:.1f}', '기관(억)': '{:.1f}'}),
                use_container_width=True, height=500
            )

            # 월별 성과
            st.markdown("#### 📅 월별 성과")
            df_j['월'] = pd.to_datetime(df_j['신호일']).dt.to_period('M').astype(str)
            monthly = df_j.groupby('월').agg(
                거래수=('수익률(%)', 'count'),
                승률=('수익률(%)', lambda x: (x > 0).mean() * 100),
                평균수익률=('수익률(%)', 'mean'),
                누적수익률=('수익률(%)', 'sum')
            ).round(2)
            st.dataframe(
                monthly.style.map(color_ret, subset=['평균수익률', '누적수익률']),
                use_container_width=True
            )

    # ── 탭3: 장중매수 상세 ──
    with tab3:
        st.markdown("### ⚡ 장중매수 전체 거래 내역")
        if df_z.empty:
            st.warning("조건에 맞는 거래가 없습니다.")
        else:
            st.success(f"총 {len(df_z)}건 · 평균 수익률: {df_z['수익률(%)'].mean():.2f}%")

            def color_ret2(val):
                if isinstance(val, (int, float)):
                    if val > 0:  return 'color: #3fb950'
                    if val < 0:  return 'color: #f85149'
                return ''

            st.dataframe(
                df_z.sort_values('수익률(%)', ascending=False)
                    .style.map(color_ret2, subset=['수익률(%)'])
                    .format({'수익률(%)': '{:+.2f}%', '진입가': '{:,}', '목표가': '{:,}',
                             '손절가': '{:,}', '청산가': '{:,}', '시총(억)': '{:,}',
                             '외인(억)': '{:.1f}', '기관(억)': '{:.1f}'}),
                use_container_width=True, height=500
            )

            df_z['월'] = pd.to_datetime(df_z['신호일']).dt.to_period('M').astype(str)
            monthly_z = df_z.groupby('월').agg(
                거래수=('수익률(%)', 'count'),
                승률=('수익률(%)', lambda x: (x > 0).mean() * 100),
                평균수익률=('수익률(%)', 'mean'),
                누적수익률=('수익률(%)', 'sum')
            ).round(2)
            st.markdown("#### 📅 월별 성과")
            st.dataframe(
                monthly_z.style.map(color_ret2, subset=['평균수익률', '누적수익률']),
                use_container_width=True
            )

    # ── 탭4: 시총별 분석 ──
    with tab4:
        st.markdown("### 🏦 시총 구간별 성과 (종가베팅 기준)")
        if df_j.empty:
            st.warning("데이터 없음")
        else:
            bins   = [0, 1000, 3000, 10000, 50000, 200000, 9999999]
            labels = ['~1천억', '1~3천억', '3천억~1조', '1조~5조', '5조~20조', '20조+']
            df_j['시총구간'] = pd.cut(df_j['시총(억)'], bins=bins, labels=labels, right=False)

            cap_stats = df_j.groupby('시총구간', observed=True).agg(
                거래수=('수익률(%)', 'count'),
                승률=('수익률(%)', lambda x: round((x > 0).mean() * 100, 1)),
                평균수익률=('수익률(%)', lambda x: round(x.mean(), 2)),
                평균익절=('수익률(%)', lambda x: round(x[x > 0].mean(), 2) if (x > 0).any() else 0),
                평균손절=('수익률(%)', lambda x: round(x[x <= 0].mean(), 2) if (x <= 0).any() else 0),
                누적수익률=('수익률(%)', lambda x: round(x.sum(), 2)),
            )

            def color_ret3(val):
                if isinstance(val, (int, float)):
                    if val > 0:  return 'color: #3fb950; font-weight:600'
                    if val < 0:  return 'color: #f85149; font-weight:600'
                return ''

            st.dataframe(
                cap_stats.style.map(color_ret3, subset=['평균수익률', '누적수익률', '평균익절', '평균손절']),
                use_container_width=True
            )

            st.markdown("---")
            st.markdown("#### 💡 시총 구간별 해석")
            if not cap_stats.empty:
                best_cap = cap_stats['평균수익률'].idxmax()
                best_wr  = cap_stats['승률'].idxmax()
                st.info(f"📈 **평균 수익률 최고 구간**: {best_cap}")
                st.info(f"🎯 **승률 최고 구간**: {best_wr}")

                worst_cap = cap_stats['평균수익률'].idxmin()
                st.warning(f"⚠️ **성과 최저 구간**: {worst_cap} — 이 구간은 필터에서 제외하거나 조건을 강화하는 걸 권장합니다.")

else:
    # 초기 안내 화면
    st.markdown("""
    <div style="text-align:center; padding:60px 0; color:#8b949e;">
        <div style="font-size:4rem;">📈</div>
        <h2 style="color:#e6edf3;">쌍끌이 수급 백테스트 시스템</h2>
        <p style="font-size:1.1rem;">
            왼쪽 사이드바에서 조건을 설정하고<br>
            <strong style="color:#3fb950;">🚀 백테스트 실행</strong> 버튼을 눌러주세요
        </p>
        <br>
        <div style="display:flex; justify-content:center; gap:30px; flex-wrap:wrap; max-width:700px; margin:0 auto;">
            <div style="background:#161b22; border:1px solid #30363d; border-radius:8px; padding:20px; min-width:180px;">
                <div style="font-size:1.5rem;">🌙</div>
                <strong>종가베팅</strong>
                <p style="font-size:0.85rem; color:#8b949e;">신호 당일 종가 진입<br>→ 익일 시초가 청산</p>
            </div>
            <div style="background:#161b22; border:1px solid #30363d; border-radius:8px; padding:20px; min-width:180px;">
                <div style="font-size:1.5rem;">⚡</div>
                <strong>장중매수</strong>
                <p style="font-size:0.85rem; color:#8b949e;">익일 시가 진입<br>→ ATR 기반 청산</p>
            </div>
            <div style="background:#161b22; border:1px solid #30363d; border-radius:8px; padding:20px; min-width:180px;">
                <div style="font-size:1.5rem;">🏦</div>
                <strong>시총별 분석</strong>
                <p style="font-size:0.85rem; color:#8b949e;">구간별 성과 비교<br>→ 최적 커트라인 도출</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
