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

# ── 1. 둘째 목요일 (한국 옵션 만기일) 계산 ───────────────────────
def get_second_thursday(year, month):
    first_day = datetime.date(year, month, 1)
    offset = (3 - first_day.weekday()) % 7   # 3 = 목요일
    first_thu = first_day + datetime.timedelta(days=offset)
    return first_thu + datetime.timedelta(days=7)

# ── 2. 설정 사이드바 ──────────────────────────────────────────────
with st.sidebar:
    st.subheader("⚙️ 조건 설정")

    ticker = st.text_input(
        "종목코드 (pykrx 형식, .KS 없이)",
        value="069500",
        help="KODEX200=069500 / 삼성전자=005930"
    )

    start_year = st.slider("백테스트 시작 연도", 2015, 2025, 2020)

    rise_threshold = st.slider(
        "상승 임계값 (%)",
        min_value=1.0, max_value=10.0, value=3.0, step=0.5,
        help="만기 전 2주 상승률이 이 값 이상이면 → 만기 후 1주일 내 최저가 매수"
    )

    st.markdown("---")
    st.markdown("""
    **매수 전략**
    - 만기 전 2주 상승률 < 임계값 → 만기 다음날 **즉시 매수**
    - 만기 전 2주 상승률 ≥ 임계값 → 만기 후 **5거래일 내 최저가** 매수

    **매도 전략**
    - 다음달 만기일 **전날(수)** 매도
    """)

# ── 3. 데이터 로드 (pykrx) ───────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(ticker_code, start_yr):
    start_str = f"{start_yr}0101"
    end_str   = datetime.date.today().strftime("%Y%m%d")
    df = krx.get_market_ohlcv_by_date(start_str, end_str, ticker_code)
    if df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).date
    # 종가(Close) 컬럼: pykrx는 '종가' 라는 한글 컬럼명 사용
    df = df.rename(columns={"종가": "Close", "저가": "Low", "고가": "High"})
    return df[["Close", "Low", "High"]].dropna()

with st.spinner("📡 KRX에서 데이터를 불러오는 중..."):
    df = load_data(ticker, start_year)

if df.empty:
    st.error("❌ 데이터를 가져오지 못했습니다. 종목코드를 확인해주세요.")
    st.stop()

st.success(f"✅ {len(df)}거래일 데이터 로드 완료 ({df.index[0]} ~ {df.index[-1]})")

# ── 4. 백테스팅 ──────────────────────────────────────────────────
trading_dates = sorted(df.index.tolist())
start_date, end_date = trading_dates[0], trading_dates[-1]

# 기간 내 모든 연/월 리스트
months = []
curr = start_date.replace(day=1)
while curr <= end_date:
    months.append((curr.year, curr.month))
    curr = (curr.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)

trade_log = []

for i in range(len(months) - 1):
    y1, m1 = months[i]
    y2, m2 = months[i + 1]

    exp1 = get_second_thursday(y1, m1)   # 이번달 만기일
    exp2 = get_second_thursday(y2, m2)   # 다음달 만기일

    # ── 만기 전 2주 상승률 계산 ──────────────────────────────
    two_weeks_before = exp1 - datetime.timedelta(days=14)
    ref_buy = next((d for d in trading_dates if d >= two_weeks_before), None)
    ref_exp = next((d for d in reversed(trading_dates) if d <= exp1), None)

    if ref_buy is None or ref_exp is None or ref_buy >= ref_exp:
        continue

    pre_rise = (float(df.loc[ref_exp, "Close"]) - float(df.loc[ref_buy, "Close"])) \
               / float(df.loc[ref_buy, "Close"]) * 100

    # ── 매수일 결정 ──────────────────────────────────────────
    buy_type = ""
    actual_buy = None
    buy_price  = None

    # 만기 다음날부터 유효한 거래일 찾기
    after_exp_dates = [d for d in trading_dates if d > exp1]

    if pre_rise >= rise_threshold:
        # 만기 후 5거래일 내 최저가 매수
        window = after_exp_dates[:5]
        if window:
            actual_buy = min(window, key=lambda d: df.loc[d, "Low"])
            buy_price  = float(df.loc[actual_buy, "Low"])
            buy_type   = f"저점매수 (2주 상승 {pre_rise:.1f}%)"
    else:
        # 만기 다음 첫 거래일 즉시 매수
        if after_exp_dates:
            actual_buy = after_exp_dates[0]
            buy_price  = float(df.loc[actual_buy, "Close"])
            buy_type   = f"즉시매수 (2주 상승 {pre_rise:.1f}%)"

    if actual_buy is None:
        continue

    # ── 매도일: 다음달 만기 전날(수)이 거래일이면 그날, 아니면 직전 거래일 ──
    target_sell = exp2 - datetime.timedelta(days=1)
    actual_sell = next((d for d in reversed(trading_dates) if d <= target_sell), None)

    if actual_sell is None or actual_sell <= actual_buy or actual_sell > end_date:
        continue

    sell_price = float(df.loc[actual_sell, "Close"])
    pct = (sell_price - buy_price) / buy_price * 100

    trade_log.append({
        "진입월":       f"{y1}-{m1:02d}",
        "매수유형":     buy_type,
        "매수일":       actual_buy,
        "매수가":       round(buy_price),
        "매도일":       actual_sell,
        "매도가":       round(sell_price),
        "수익률(%)":    round(pct, 2),
    })

# ── 5. 누적 수익률 계산 ──────────────────────────────────────────
df["in_trade"] = False
df["daily_ret"] = df["Close"].pct_change().fillna(0)

for trade in trade_log:
    b, s = trade["매수일"], trade["매도일"]
    mask = (df.index > b) & (df.index <= s)
    df.loc[mask, "in_trade"] = True

df["strategy_daily"] = df["daily_ret"].where(df["in_trade"], 0)
df["전략 누적수익"] = (1 + df["strategy_daily"]).cumprod() - 1
df["Buy & Hold"]   = (df["Close"] / df["Close"].iloc[0]) - 1

# ── 6. 결과 출력 ─────────────────────────────────────────────────
strat_final = df["전략 누적수익"].iloc[-1] * 100
bh_final    = df["Buy & Hold"].iloc[-1]   * 100

if not trade_log:
    st.warning("조건에 맞는 거래가 없습니다. 설정을 바꿔보세요.")
    st.stop()

trade_df = pd.DataFrame(trade_log)
wins     = (trade_df["수익률(%)"] > 0).sum()
win_rate = wins / len(trade_df) * 100

# 요약 지표
st.subheader("📊 백테스트 결과 요약")
c1, c2, c3, c4 = st.columns(4)
c1.metric("전략 누적수익",  f"{strat_final:.2f}%",
          delta=f"{strat_final - bh_final:.2f}%p vs B&H")
c2.metric("Buy & Hold",    f"{bh_final:.2f}%")
c3.metric("승률",           f"{win_rate:.1f}%",
          delta=f"{wins}승 {len(trade_df)-wins}패")
c4.metric("총 거래수",      f"{len(trade_df)}회")

c5, c6, c7 = st.columns(3)
c5.metric("평균 수익률",   f"{trade_df['수익률(%)'].mean():.2f}%")
c6.metric("최대 이익",     f"+{trade_df['수익률(%)'].max():.2f}%")
c7.metric("최대 손실",     f"{trade_df['수익률(%)'].min():.2f}%")

# 차트
st.subheader("📈 누적 수익률 추이")
chart_df = (df[["전략 누적수익", "Buy & Hold"]] * 100).rename(
    columns={"전략 누적수익": "전략 (옵션주기 매매)", "Buy & Hold": "단순 보유"}
)
st.line_chart(chart_df)

# 매수 유형별 통계
st.subheader("🔍 매수 유형별 분석")
type_col = "즉시매수" if "즉시" in trade_df["매수유형"].iloc[0] else "저점매수"
trade_df["유형"] = trade_df["매수유형"].apply(
    lambda x: "즉시매수" if "즉시" in x else "저점매수"
)
type_stats = trade_df.groupby("유형")["수익률(%)"].agg(
    거래수="count", 평균수익="mean", 승률=lambda x: (x > 0).mean() * 100
).round(2)
st.dataframe(type_stats, use_container_width=True)

# 세부 거래 내역
st.subheader("📋 세부 매매 기록")
display_df = trade_df.set_index("진입월")[
    ["매수유형", "매수일", "매수가", "매도일", "매도가", "수익률(%)"]
]
# 수익률 색상 강조
def color_return(val):
    color = "color: #10b981" if val > 0 else "color: #ef4444"
    return color

st.dataframe(
    display_df.style.applymap(color_return, subset=["수익률(%)"]),
    use_container_width=True
)
