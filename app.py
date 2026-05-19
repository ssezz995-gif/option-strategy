import os
import datetime
import pandas as pd
import streamlit as st
from pykrx import stock as krx

# KRX 로그인 (Streamlit secrets → 환경변수)
os.environ["KRX_ID"] = st.secrets["KRX_ID"]
os.environ["KRX_PW"] = st.secrets["KRX_PW"]

st.set_page_config(page_title="옵션만기일 전략 검증", layout="wide")

st.title("📈 옵션 만기일 주기 전략 검증기")
st.caption("만기일 직후 매수 ➡️ 다음 만기일 직전 매도")

# ── 1. 둘째 목요일 계산 ───────────────────────────────────────────
def get_second_thursday(year, month):
    first_day = datetime.date(year, month, 1)
    offset = (3 - first_day.weekday()) % 7
    first_thu = first_day + datetime.timedelta(days=offset)
    return first_thu + datetime.timedelta(days=7)

# ── 2. 사이드바 설정 ──────────────────────────────────────────────
with st.sidebar:
    st.subheader("⚙️ 조건 설정")

    ticker = st.text_input(
        "종목코드 (pykrx 형식, .KS 없이)",
        value="069500",
        help="KODEX200=069500 / 삼성전자=005930"
    )
    start_year = st.slider("백테스트 시작 연도", 2015, 2025, 2020)
    rise_threshold = st.slider(
        "상승 임계값 (%)", min_value=1.0, max_value=10.0, value=3.0, step=0.5,
        help="만기 전 2주 상승률이 이 값 이상이면 저점 탐색 매수로 전환"
    )
    low_window = st.slider(
        "저점 탐색 기간 (거래일)", min_value=1, max_value=15, value=5,
        help="만기일 후 며칠 내를 탐색할지 (5=1주, 10=2주)"
    )
    ma_band = st.slider(
        "이격도 허용 범위 (%)", min_value=0.0, max_value=5.0, value=2.0, step=0.5,
        help="이동평균선 위 몇 % 이내까지를 '터치'로 볼지 (이격도)"
    )

    st.markdown("---")
    st.markdown(f"""
**매도 전략**
- 다음달 만기일 **전날(수)** 매도

**저점 탐색 4가지 방식 비교**
- A: 단순 최저가
- B: 5일선 터치 (±{ma_band}%)
- C: 20일선 터치 (±{ma_band}%)
- D: 5일선 또는 20일선 터치
    """)

# ── 3. 데이터 로드 ───────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(ticker_code, start_yr):
    start_str = f"{start_yr}0101"
    end_str   = datetime.date.today().strftime("%Y%m%d")
    df = krx.get_market_ohlcv_by_date(start_str, end_str, ticker_code)
    if df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).date
    df = df.rename(columns={"종가": "Close", "저가": "Low", "고가": "High"})
    df = df[["Close", "Low", "High"]].dropna()
    df["MA5"]  = df["Close"].rolling(5).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    return df

with st.spinner("📡 KRX에서 데이터를 불러오는 중..."):
    df = load_data(ticker, start_year)

if df.empty:
    st.error("❌ 데이터를 가져오지 못했습니다. 종목코드를 확인해주세요.")
    st.stop()

st.success(f"✅ {len(df)}거래일 데이터 로드 완료 ({df.index[0]} ~ {df.index[-1]})")

# ── 4. 백테스팅 공통 함수 ────────────────────────────────────────
trading_dates = sorted(df.index.tolist())
start_date, end_date = trading_dates[0], trading_dates[-1]

months = []
curr = start_date.replace(day=1)
while curr <= end_date:
    months.append((curr.year, curr.month))
    curr = (curr.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)

def touches_ma(row, ma_col, band_pct):
    """저가가 이동평균선 위 band_pct% 이내면 터치로 판단"""
    ma = row[ma_col]
    if pd.isna(ma):
        return False
    return row["Low"] <= ma * (1 + band_pct / 100)

def run_backtest(buy_mode):
    """
    buy_mode: 'A' 단순최저가 / 'B' 5일선 / 'C' 20일선 / 'D' 5또는20일선
    임계값 미만이면 무조건 즉시매수
    """
    trade_log = []
    low_day_dist = []  # 저점 도달 거래일차 기록

    for i in range(len(months) - 1):
        y1, m1 = months[i]
        y2, m2 = months[i + 1]

        exp1 = get_second_thursday(y1, m1)
        exp2 = get_second_thursday(y2, m2)

        # 만기 전 2주 상승률
        two_weeks_before = exp1 - datetime.timedelta(days=14)
        ref_buy = next((d for d in trading_dates if d >= two_weeks_before), None)
        ref_exp = next((d for d in reversed(trading_dates) if d <= exp1), None)
        if ref_buy is None or ref_exp is None or ref_buy >= ref_exp:
            continue

        pre_rise = (float(df.loc[ref_exp, "Close"]) - float(df.loc[ref_buy, "Close"])) \
                   / float(df.loc[ref_buy, "Close"]) * 100

        after_exp_dates = [d for d in trading_dates if d > exp1]
        actual_buy = None
        buy_price  = None
        buy_type   = ""
        low_day    = None  # 몇 번째 거래일에 저점 도달했는지

        if pre_rise >= rise_threshold:
            window = after_exp_dates[:low_window]

            if buy_mode == "A":
                # 단순 최저가
                if window:
                    idx = min(range(len(window)), key=lambda i: df.loc[window[i], "Low"])
                    actual_buy = window[idx]
                    buy_price  = float(df.loc[actual_buy, "Low"])
                    buy_type   = "저점매수(최저가)"
                    low_day    = idx + 1

            elif buy_mode in ("B", "C", "D"):
                ma_col_map = {"B": ["MA5"], "C": ["MA20"], "D": ["MA5", "MA20"]}
                cols = ma_col_map[buy_mode]
                for day_idx, d in enumerate(window):
                    row = df.loc[d]
                    hit = any(touches_ma(row, col, ma_band) for col in cols)
                    if hit:
                        actual_buy = d
                        buy_price  = float(row["Low"])
                        label = {"B": "5일선", "C": "20일선", "D": "5/20일선"}[buy_mode]
                        buy_type   = f"저점매수({label}터치)"
                        low_day    = day_idx + 1
                        break
                # 탐색 기간 내 터치 없으면 → 즉시매수로 폴백
                if actual_buy is None and after_exp_dates:
                    actual_buy = after_exp_dates[0]
                    buy_price  = float(df.loc[actual_buy, "Close"])
                    buy_type   = "즉시매수(터치없음)"
        else:
            if after_exp_dates:
                actual_buy = after_exp_dates[0]
                buy_price  = float(df.loc[actual_buy, "Close"])
                buy_type   = f"즉시매수(2주 {pre_rise:.1f}%)"

        if actual_buy is None:
            continue

        # 매도일
        target_sell = exp2 - datetime.timedelta(days=1)
        actual_sell = next((d for d in reversed(trading_dates) if d <= target_sell), None)
        if actual_sell is None or actual_sell <= actual_buy or actual_sell > end_date:
            continue

        sell_price = float(df.loc[actual_sell, "Close"])
        pct = (sell_price - buy_price) / buy_price * 100

        trade_log.append({
            "진입월":    f"{y1}-{m1:02d}",
            "매수유형":  buy_type,
            "매수일":    actual_buy,
            "매수가":    round(buy_price),
            "매도일":    actual_sell,
            "매도가":    round(sell_price),
            "수익률(%)": round(pct, 2),
        })

        if low_day is not None:
            low_day_dist.append(low_day)

    return pd.DataFrame(trade_log), low_day_dist

# ── 5. 4가지 방식 실행 ───────────────────────────────────────────
modes = {
    "A: 단순 최저가":      "A",
    "B: 5일선 터치":       "B",
    "C: 20일선 터치":      "C",
    "D: 5일선 or 20일선":  "D",
}

results = {}
for label, mode in modes.items():
    tdf, dist = run_backtest(mode)
    results[label] = (tdf, dist)

# ── 6. 방식별 누적수익률 계산 ────────────────────────────────────
def calc_cumulative(trade_df):
    dfc = df[["Close"]].copy()
    dfc["in_trade"]  = False
    dfc["daily_ret"] = dfc["Close"].pct_change().fillna(0)
    for _, row in trade_df.iterrows():
        mask = (dfc.index > row["매수일"]) & (dfc.index <= row["매도일"])
        dfc.loc[mask, "in_trade"] = True
    dfc["strat_daily"] = dfc["daily_ret"].where(dfc["in_trade"], 0)
    dfc["cum"] = (1 + dfc["strat_daily"]).cumprod() - 1
    return dfc["cum"]

# ── 7. 비교 요약 테이블 ──────────────────────────────────────────
st.subheader("📊 매수 방식별 성과 비교")

bh_final = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100

summary_rows = []
cum_chart = {}

for label, (tdf, _) in results.items():
    if tdf.empty:
        continue
    cum = calc_cumulative(tdf)
    strat_final = cum.iloc[-1] * 100
    wins = (tdf["수익률(%)"] > 0).sum()
    summary_rows.append({
        "방식":        label,
        "누적수익(%)": round(strat_final, 2),
        "B&H대비(%p)": round(strat_final - bh_final, 2),
        "승률(%)":     round(wins / len(tdf) * 100, 1),
        "평균수익(%)": round(tdf["수익률(%)"].mean(), 2),
        "최대이익(%)": round(tdf["수익률(%)"].max(), 2),
        "최대손실(%)": round(tdf["수익률(%)"].min(), 2),
        "거래수":      len(tdf),
    })
    cum_chart[label] = cum * 100

summary_df = pd.DataFrame(summary_rows).set_index("방식")

# 누적수익 기준 색상 강조
def highlight_best(s):
    is_max = s == s.max()
    return ["background-color: #d1fae5; font-weight:bold" if v else "" for v in is_max]

st.dataframe(
    summary_df.style.apply(highlight_best, subset=["누적수익(%)", "승률(%)", "평균수익(%)"]),
    use_container_width=True
)

# B&H 추가
bh_series = (df["Close"] / df["Close"].iloc[0] - 1) * 100
cum_chart["📌 Buy & Hold"] = bh_series

st.subheader("📈 누적 수익률 추이 비교")
st.line_chart(pd.DataFrame(cum_chart))

# ── 8. 저점 도달일 분포 ──────────────────────────────────────────
st.subheader("📅 저점 도달 거래일차 분포 (저점매수 발생 시)")

dist_rows = []
for label, (_, dist) in results.items():
    if not dist:
        continue
    total = len(dist)
    d = pd.Series(dist)
    dist_rows.append({
        "방식":              label,
        "1~2일차(금~월) %":  round((d <= 2).sum() / total * 100, 1),
        "3일차(화) %":       round((d == 3).sum() / total * 100, 1),
        "4~5일차(수~목) %":  round((d >= 4).sum() / total * 100, 1),
        "평균 도달일":        round(d.mean(), 1),
        "샘플수":            total,
    })

if dist_rows:
    st.dataframe(pd.DataFrame(dist_rows).set_index("방식"), use_container_width=True)

# ── 9. 세부 거래 내역 (방식 선택) ────────────────────────────────
st.subheader("📋 세부 매매 기록")
selected = st.selectbox("방식 선택", list(results.keys()))
sel_df = results[selected][0]

if not sel_df.empty:
    def color_return(val):
        return "color: #10b981" if val > 0 else "color: #ef4444"

    st.dataframe(
        sel_df.set_index("진입월").style.applymap(color_return, subset=["수익률(%)"]),
        use_container_width=True
    )

