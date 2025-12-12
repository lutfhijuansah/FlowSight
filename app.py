import streamlit as st
import pandas as pd
from pathlib import Path
import re

# ============ CONFIG ============
DATA_DIR = Path("data")

# Base classification
ACC_THRESHOLD_RATIO = 0.05          # 5% of max |net|
MAX_CHURN_NET_RATIO = 0.15          # churner if |net|/activity < 15%

# Signal thresholds (universal-ish)
EARLY_SIGNAL_PCT = 15.0             # early warning
CONFIRM_SIGNAL_PCT = 25.0           # confirmed

# Market cap proxy by TVAL (1-side)
BIGCAP_TVAL = 1e12                  # ≥ 1T
MIDCAP_TVAL = 1e11                  # 100B – 1T

# Preset Top N
TOP_N_BIGCAP = 5
TOP_N_MIDCAP = 3
TOP_N_SMALLCAP = 2

# Min activity share (% of TVAL-based activity share)
MIN_SHARE_BIGCAP = 3.0
MIN_SHARE_MIDCAP = 5.0
MIN_SHARE_SMALLCAP = 8.0

# Strong threshold floor: minimal % of TVAL
ACC_FLOOR_PCT_TVAL = 1.0            # 1% of TVAL


# ============ FILE HELPERS ============

def find_latest_file():
    if not DATA_DIR.exists():
        return None
    files = list(DATA_DIR.glob("*.csv"))
    if not files:
        return None
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return files[0]


def _read_head_text(file_obj_or_path, max_bytes=8000):
    """Read a bit of header text for metadata parse; keep pointer safe for uploaded files."""
    if hasattr(file_obj_or_path, "read"):
        pos = file_obj_or_path.tell()
        file_obj_or_path.seek(0)
        raw = file_obj_or_path.read(max_bytes)
        if isinstance(raw, bytes):
            text = raw.decode("utf-8", errors="ignore")
        else:
            text = str(raw)
        file_obj_or_path.seek(pos)
        return text
    else:
        try:
            return Path(file_obj_or_path).read_text(encoding="utf-8", errors="ignore")[:max_bytes]
        except Exception:
            return ""


def parse_metadata(file_obj_or_path):
    """
    Extract:
    - stock_code
    - start_date
    - end_date
    - mode (Value/Net) if present
    """
    text = _read_head_text(file_obj_or_path)

    stock_code = "-"
    start_date = "-"
    end_date = "-"
    mode = "-"

    m_stock = re.search(r"ToBrokerCode[\t, ]+([A-Z]{2,8})", text)
    if m_stock:
        stock_code = m_stock.group(1)

    m_start = re.search(r"Start[\t, ]+(\d{4}-\d{2}-\d{2})", text)
    m_end = re.search(r"End[\t, ]+(\d{4}-\d{2}-\d{2})", text)
    if m_start:
        start_date = m_start.group(1)
    if m_end:
        end_date = m_end.group(1)

    m_mode = re.search(r"Mode[\t, ]+([A-Za-z]+)", text)
    if m_mode:
        mode = m_mode.group(1)

    return {
        "stock_code": stock_code,
        "start_date": start_date,
        "end_date": end_date,
        "mode": mode,
    }


# ============ FORMAT HELPERS ============

def format_short(num) -> str:
    """Format numbers into K/M/B/T WITHOUT unit suffix."""
    if pd.isna(num):
        return "-"
    num = float(num)
    a = abs(num)
    if a >= 1e12:
        return f"{num/1e12:.2f}T"
    if a >= 1e9:
        return f"{num/1e9:.2f}B"
    if a >= 1e6:
        return f"{num/1e6:.2f}M"
    if a >= 1e3:
        return f"{num/1e3:.0f}K"
    return f"{num:.0f}"


def fmt_pct(x) -> str:
    if pd.isna(x):
        return "-"
    return f"{float(x):.2f}%"


def is_valid_broker(x: str) -> bool:
    if x is None:
        return False
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return False
    if s == "--":
        return False
    return True


# ============ DATA LOADER ============

def load_broker_csv(file) -> pd.DataFrame:
    """
    Load broksum CSV:
    - First 2 rows are metadata
    - Tab-separated
    - Columns: BY, BLot, BVal, BAvg, #, SL, SLot, SVal, SAvg
    """
    if hasattr(file, "seek"):
        file.seek(0)

    df = pd.read_csv(file, sep="\t", skiprows=2)

    df = df.rename(columns={
        "BY": "buyer_broker",
        "BLot": "buy_lot",
        "BVal": "buy_val",
        "BAvg": "buy_avg",
        "SL": "seller_broker",
        "SLot": "sell_lot",
        "SVal": "sell_val",
        "SAvg": "sell_avg",
    })

    keep = [
        "buyer_broker", "buy_lot", "buy_val", "buy_avg",
        "#", "seller_broker", "sell_lot", "sell_val", "sell_avg"
    ]
    df = df[[c for c in keep if c in df.columns]]

    # numeric cleaning
    for col in ["buy_lot", "buy_val", "buy_avg", "sell_lot", "sell_val", "sell_avg"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # broker strings
    for c in ["buyer_broker", "seller_broker"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    # drop totally empty
    df = df.dropna(subset=["buyer_broker", "seller_broker"], how="all")
    return df


# ============ CORE FIX: AGG BUY & SELL THEN MERGE ============

def build_broker_table(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Broksum export is TWO ranked lists (BUY and SELL). Rows are NOT paired deals.
    Correct way:
    - Aggregate buy side per broker
    - Aggregate sell side per broker
    - Merge on broker
    """
    buy = df_raw[["buyer_broker", "buy_val", "buy_lot", "buy_avg"]].copy()
    buy = buy.dropna(subset=["buyer_broker"])
    buy = buy[buy["buyer_broker"].apply(is_valid_broker)]
    buy = buy.rename(columns={"buyer_broker": "broker"})
    buy = buy.groupby("broker", as_index=False).agg(
        buy_val=("buy_val", "sum"),
        buy_lot=("buy_lot", "sum"),
        buy_avg=("buy_avg", "mean"),
    )

    sell = df_raw[["seller_broker", "sell_val", "sell_lot", "sell_avg"]].copy()
    sell = sell.dropna(subset=["seller_broker"])
    sell = sell[sell["seller_broker"].apply(is_valid_broker)]
    sell = sell.rename(columns={"seller_broker": "broker"})
    sell = sell.groupby("broker", as_index=False).agg(
        sell_val=("sell_val", "sum"),
        sell_lot=("sell_lot", "sum"),
        sell_avg=("sell_avg", "mean"),
    )

    df = pd.merge(buy, sell, on="broker", how="outer").fillna(0.0)

    df["net_val"] = df["buy_val"] - df["sell_val"]
    df["net_lot"] = df["buy_lot"] - df["sell_lot"]
    df["activity_val"] = df["buy_val"] + df["sell_val"]  # turnover (2x TVAL)

    # keep active
    df = df[df["activity_val"] > 0].copy()
    return df


# ============ ADAPTIVE PRESET ============

def get_market_preset(market_tval: float):
    """
    Decide preset based on market activity (TVAL).
    """
    if market_tval >= BIGCAP_TVAL:
        return {"mode": "BIG-CAP", "top_n": TOP_N_BIGCAP, "min_share": MIN_SHARE_BIGCAP}
    elif market_tval >= MIDCAP_TVAL:
        return {"mode": "MID-CAP", "top_n": TOP_N_MIDCAP, "min_share": MIN_SHARE_MIDCAP}
    else:
        return {"mode": "SMALL-CAP", "top_n": TOP_N_SMALLCAP, "min_share": MIN_SHARE_SMALLCAP}


# ============ ANALYTICS LOGIC ============

def enrich_broker_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TVAL (1-side) market value
    market_buy = df["buy_val"].sum()
    market_sell = df["sell_val"].sum()
    market_tval = max(market_buy, market_sell) or 1.0  # avoid zero

    # activity share should use TVAL style denominator for readability
    df["activity_share_pct"] = (df["activity_val"] / (2 * market_tval)) * 100
    df["activity_share_pct"] = df["activity_share_pct"].fillna(0.0)

    # churn ratio based on value
    df["net_ratio"] = df["net_val"].abs() / df["activity_val"].replace(0, pd.NA)
    df["net_ratio"] = df["net_ratio"].fillna(0.0)

    return df


def classify_roles(df: pd.DataFrame, min_share: float) -> pd.DataFrame:
    df = df.copy()

    max_abs_net = df["net_val"].abs().max()

    market_buy = df["buy_val"].sum()
    market_sell = df["sell_val"].sum()
    market_tval = max(market_buy, market_sell) or 1.0

    # Strong threshold = max(5% of max |net|, floor% of TVAL)
    acc_threshold = max(
        ACC_THRESHOLD_RATIO * max_abs_net,
        (ACC_FLOOR_PCT_TVAL / 100.0) * market_tval
    )

    def classify(row):
        if row["activity_share_pct"] < min_share:
            return "minor"

        if row["net_val"] >= acc_threshold:
            return "strong_accumulator"
        elif row["net_val"] <= -acc_threshold:
            return "strong_distributor"
        elif row["net_ratio"] < MAX_CHURN_NET_RATIO:
            return "churner"
        else:
            return "neutral"

    df["role"] = df.apply(classify, axis=1)
    return df


def compute_signal(df: pd.DataFrame, top_n: int):
    """
    Strength uses TVAL as denominator (1-side), not turnover (2-side).
    """
    df = df.copy()

    market_buy = df["buy_val"].sum()
    market_sell = df["sell_val"].sum()
    market_tval = max(market_buy, market_sell) or 1.0

    # total net across all brokers should be ~0 (zero-sum)
    market_net = df["net_val"].sum()

    acc = df[df["role"] == "strong_accumulator"].sort_values("net_val", ascending=False)
    dist = df[df["role"] == "strong_distributor"].sort_values("net_val")

    top_acc_net = acc.head(top_n)["net_val"].sum()
    top_dist_net = dist.head(top_n)["net_val"].sum()

    # strength as % of TVAL
    acc_strength = (top_acc_net / market_tval) * 100
    dist_strength = (abs(top_dist_net) / market_tval) * 100

    count_acc = len(acc)
    count_dist = len(dist)

    severity = "neutral"
    label = "WAIT"
    reasons = []

    # Confirmed
    if acc_strength >= CONFIRM_SIGNAL_PCT and market_net > 0 and count_acc >= 2:
        severity = "bullish"
        label = "CONFIRMED_ACCUMULATION"
        reasons.append(
            f"Confirmed Accumulation: Top {top_n} accumulators net {acc_strength:.1f}% dari TVAL (≥ {CONFIRM_SIGNAL_PCT:.0f}%)."
        )

    elif dist_strength >= CONFIRM_SIGNAL_PCT and market_net < 0 and count_dist >= 2:
        severity = "bearish"
        label = "CONFIRMED_DISTRIBUTION"
        reasons.append(
            f"Confirmed Distribution: Top {top_n} distributors net {dist_strength:.1f}% dari TVAL (≥ {CONFIRM_SIGNAL_PCT:.0f}%)."
        )

    # Early
    elif acc_strength >= EARLY_SIGNAL_PCT and market_net > 0 and count_acc >= 2:
        severity = "early_bullish"
        label = "EARLY_ACCUMULATION"
        reasons.append(
            f"Early Accumulation: Top {top_n} accumulators net {acc_strength:.1f}% dari TVAL (≥ {EARLY_SIGNAL_PCT:.0f}% tapi < {CONFIRM_SIGNAL_PCT:.0f}%)."
        )
        reasons.append("No Action Yet: tunggu konfirmasi price action / volume.")

    elif dist_strength >= EARLY_SIGNAL_PCT and market_net < 0 and count_dist >= 2:
        severity = "early_bearish"
        label = "EARLY_DISTRIBUTION"
        reasons.append(
            f"Early Distribution: Top {top_n} distributors net {dist_strength:.1f}% dari TVAL (≥ {EARLY_SIGNAL_PCT:.0f}% tapi < {CONFIRM_SIGNAL_PCT:.0f}%)."
        )
        reasons.append("No Action Yet: tunggu konfirmasi breakdown / rejection.")

    else:
        reasons.append("Belum ada dominasi kuat oleh broker besar. (Wait & see)")

    # Show true market numbers
    reasons.append(f"TVAL: {market_tval:,.0f}.")
    # market_net can be near 0; keep for transparency
    reasons.append(f"Total net (≈0 normal): {market_net:,.0f}.")

    return {
        "label": label,
        "severity": severity,
        "reasons": " ".join(reasons),
        "market_tval": market_tval,
        "market_turnover": market_buy + market_sell,
        "market_net": market_net,
        "acc_strength": acc_strength,
        "dist_strength": dist_strength,
        "top_n": top_n,
    }


# ============ STREAMLIT UI ============

def main():
    st.set_page_config(page_title="Bandar Tracker", layout="wide")
    st.title("📊 Bandar Tracker – Broker Summary Analyzer")

    st.sidebar.header("Data Source")

    uploaded_file = st.sidebar.file_uploader("Upload broksum CSV", type=["csv", "txt"])

    latest_file = None
    if uploaded_file is None:
        latest_file = find_latest_file()
        if latest_file:
            st.sidebar.info(f"Using latest local file: `{latest_file.name}`")
        else:
            st.sidebar.warning("No uploaded file and no local file found in `data/` folder.")

    if uploaded_file is None and latest_file is None:
        st.stop()

    source_file = uploaded_file if uploaded_file is not None else latest_file

    # metadata
    meta = parse_metadata(source_file)

    # load
    try:
        df_raw = load_broker_csv(source_file)
    except Exception as e:
        st.error(f"Failed to load file: {e}")
        st.stop()

    # build broker table (correct)
    df_broker = build_broker_table(df_raw)

    # compute market TVAL and preset
    market_buy = df_broker["buy_val"].sum()
    market_sell = df_broker["sell_val"].sum()
    market_tval = max(market_buy, market_sell) or 1.0

    preset = get_market_preset(market_tval)

    # enrich + classify
    df = enrich_broker_metrics(df_broker)
    df = classify_roles(df, min_share=preset["min_share"])

    # signal
    signal = compute_signal(df, top_n=preset["top_n"])

    # ===== HEADER =====
    st.markdown(
        f"### 🏷️ Saham: **{meta['stock_code']}**  \n"
        f"📅 Periode data: **{meta['start_date']}** s/d **{meta['end_date']}**  \n"
        f"⚙️ Preset: **{preset['mode']}** | Top {preset['top_n']} | Min share {preset['min_share']}%"
    )

    with st.sidebar.expander("Rule yang dipakai (adaptif)", expanded=False):
        st.write(f"- Strong acc/dist: max({ACC_THRESHOLD_RATIO*100:.1f}% dari max |net|, {ACC_FLOOR_PCT_TVAL:.1f}% dari TVAL)")
        st.write(f"- Major broker: activity share ≥ {preset['min_share']:.1f}%")
        st.write(f"- Churner: |net|/activity < {MAX_CHURN_NET_RATIO*100:.1f}%")
        st.write(f"- Early: {EARLY_SIGNAL_PCT:.0f}% | Confirm: {CONFIRM_SIGNAL_PCT:.0f}% (top net / TVAL) + min 2 broker strong")

    # ===== SIGNAL =====
    st.subheader("🎯 Bandar Signal")

    sev = signal["severity"]
    if sev == "bullish":
        st.markdown("### 🟢 Confirmed Accumulation")
    elif sev == "bearish":
        st.markdown("### 🔴 Confirmed Distribution")
    elif sev == "early_bullish":
        st.markdown("### 🟠 Early Accumulation (No Action Yet)")
    elif sev == "early_bearish":
        st.markdown("### 🟠 Early Distribution (No Action Yet)")
    else:
        st.markdown("### 🟡 No Clear Direction (Wait)")

    st.write(signal["reasons"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("TVAL (Market Value)", format_short(signal["market_tval"]))
    with col2:
        st.metric("Turnover (Buy+Sell)", format_short(signal["market_turnover"]))
    with col3:
        st.metric(f"Top {signal['top_n']} Acc Strength", f"{signal['acc_strength']:.2f}%")
    with col4:
        st.metric(f"Top {signal['top_n']} Dist Strength", f"{signal['dist_strength']:.2f}%")

    st.markdown("---")

    # ===== TABLES =====
    st.subheader("Broker Roles")

    df_disp = df.copy()
    df_disp["net_val_fmt"] = df_disp["net_val"].map(format_short)
    df_disp["net_lot_fmt"] = df_disp["net_lot"].map(format_short)
    df_disp["activity_share_pct_fmt"] = df_disp["activity_share_pct"].map(fmt_pct)
    df_disp["net_ratio_pct_fmt"] = (df_disp["net_ratio"] * 100).map(fmt_pct)

    # Accumulators
    st.markdown("#### 🟢 Strong Accumulators")
    acc = df_disp[df_disp["role"] == "strong_accumulator"].sort_values("net_val", ascending=False)
    st.dataframe(
        acc[["broker", "net_val_fmt", "net_lot_fmt", "buy_avg", "activity_share_pct_fmt"]],
        use_container_width=True,
        hide_index=True
    )

    # Distributors
    st.markdown("#### 🔴 Strong Distributors")
    dist = df_disp[df_disp["role"] == "strong_distributor"].sort_values("net_val")
    st.dataframe(
        dist[["broker", "net_val_fmt", "net_lot_fmt", "sell_avg", "activity_share_pct_fmt"]],
        use_container_width=True,
        hide_index=True
    )

    # Churners
    st.markdown("#### 🔁 Churners (Tukar Barang / Market Making)")
    churn = df_disp[df_disp["role"] == "churner"].sort_values("activity_val", ascending=False)
    st.dataframe(
        churn[["broker", "net_val_fmt", "net_lot_fmt", "buy_avg", "sell_avg",
               "activity_share_pct_fmt", "net_ratio_pct_fmt"]],
        use_container_width=True,
        hide_index=True
    )

    # Column explain
    st.markdown("##### ℹ️ Penjelasan Kolom (Sederhana)")
    st.markdown(
        """
- **net_val_fmt**: net value broker = beli − jual (berdasarkan nilai transaksi).
- **net_lot_fmt**: net lot broker = lot beli − lot jual (berdasarkan jumlah lot).
- **buy_avg / sell_avg**: harga rata-rata broker saat beli / jual.
- **activity_share_pct_fmt**: porsi aktivitas broker dibanding total market (setara “porsi transaksi”).
- **net_ratio_pct_fmt**: `|net| / (buy+sell)` → kecil berarti cenderung tukar barang / market making.
        """
    )

    # Final conclusion
    st.subheader("📌 Kesimpulan")
    if sev == "bullish":
        st.success("✅ Bandar terlihat akumulasi dominan. Fokus cari entry aman (pullback/support) + konfirmasi price action.")
    elif sev == "bearish":
        st.error("⚠️ Bandar terlihat distribusi dominan. Hati-hati hold, pertimbangkan exit bertahap + konfirmasi breakdown/rejection.")
    elif sev == "early_bullish":
        st.warning("🟠 Early akumulasi: mulai terlihat ngumpul, tapi belum dominan. Observasi dulu (No Action Yet).")
    elif sev == "early_bearish":
        st.warning("🟠 Early distribusi: mulai terlihat lepas, tapi belum dominan. Observasi dulu (No Action Yet).")
    else:
        st.info("🟡 Belum ada dominasi bandar yang jelas. Wait & see.")

    st.caption(
        "Catatan: Analisis ini berbasis broker summary, bukan data transaksi per deal. "
        "Gunakan sebagai alat bantu, bukan jaminan profit."
    )


if __name__ == "__main__":
    main()
