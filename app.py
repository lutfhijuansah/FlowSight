import streamlit as st
import pandas as pd
from pathlib import Path

# ============ CONFIG ============
DATA_DIR = Path("data")  # local folder for your CSV files

# Default classification & signal settings (best-practice, bisa dipakai harian / mingguan / bulanan)
ACC_THRESHOLD_RATIO = 0.05      # 5% of max |net| to be strong acc/dist
MIN_SHARE_PCT = 5.0             # min activity share to be 'major'
MAX_CHURN_NET_RATIO = 0.15      # 15% net/activity to be churner
TOP_N_FOR_SIGNAL = 3            # top N brokers considered for signal
ACC_SIGNAL_PCT = 30.0           # % activity for bullish signal
DIST_SIGNAL_PCT = 30.0          # % activity for bearish signal


# ============ DATA LOADER ============

def find_latest_file():
    """Return the newest CSV file in data/ folder, or None if empty."""
    if not DATA_DIR.exists():
        return None
    files = list(DATA_DIR.glob("*.csv"))
    if not files:
        return None
    # sort by modified time desc
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return files[0]


def load_broker_csv(file) -> pd.DataFrame:
    """
    Load broker summary CSV with the same format as CUANToBroker:
    - First 2 rows are metadata
    - Tab-separated
    - Columns: BY, BLot, BVal, BAvg, #, SL, SLot, SVal, SAvg
    """
    df = pd.read_csv(file, sep="\t", skiprows=2)

    rename_map = {
        "BY": "buyer_broker",
        "BLot": "buy_lot",
        "BVal": "buy_val",
        "BAvg": "buy_avg",
        "SL": "seller_broker",
        "SLot": "sell_lot",
        "SVal": "sell_val",
        "SAvg": "sell_avg",
    }
    df = df.rename(columns=rename_map)

    # Keep only needed columns (if there are extra)
    cols_keep = [
        "buyer_broker", "buy_lot", "buy_val", "buy_avg",
        "#", "seller_broker", "sell_lot", "sell_val", "sell_avg"
    ]
    df = df[[c for c in cols_keep if c in df.columns]]

    # Clean numeric columns: remove commas & convert to numeric
    for col in ["buy_lot", "buy_val", "buy_avg", "sell_lot", "sell_val", "sell_avg"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop completely empty rows if any (buyer & seller kosong)
    df = df.dropna(subset=["buyer_broker", "seller_broker"], how="all")

    return df


# ============ ANALYTICS LOGIC ============

def enrich_broker_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add net, activity, shares, classification, etc."""
    df = df.copy()

    # Basic metrics
    df["net_val"] = df["buy_val"] - df["sell_val"]
    df["activity_val"] = df["buy_val"] + df["sell_val"]

    total_activity = df["activity_val"].sum()
    if total_activity > 0:
        df["activity_share_pct"] = df["activity_val"] / total_activity * 100
    else:
        df["activity_share_pct"] = 0.0

    # isi NaN dengan 0 supaya broker seller-only nggak bikin noise
    df["activity_share_pct"] = df["activity_share_pct"].fillna(0.0)

    # Net ratio vs activity (untuk churner detection)
    df["net_ratio"] = df["net_val"].abs() / df["activity_val"].replace(0, pd.NA)
    df["net_ratio"] = df["net_ratio"].fillna(0.0)

    return df


def classify_roles(
    df: pd.DataFrame,
    acc_threshold_ratio: float = ACC_THRESHOLD_RATIO,
    min_share: float = MIN_SHARE_PCT,
    max_churn_net_ratio: float = MAX_CHURN_NET_RATIO
) -> pd.DataFrame:
    """
    Classify brokers based on:
    - acc_threshold_ratio: % of max |net| to be considered strong acc/dist
    - min_share: minimum % of activity to be considered a 'major' player
    - max_churn_net_ratio: max |net| / activity to be considered churner
    """
    df = df.copy()

    max_abs_net = df["net_val"].abs().max()
    acc_threshold = acc_threshold_ratio * max_abs_net

    def classify(row):
        # broker kecil diabaikan
        if row["activity_share_pct"] < min_share:
            return "minor"

        if row["net_val"] >= acc_threshold:
            return "strong_accumulator"
        elif row["net_val"] <= -acc_threshold:
            return "strong_distributor"
        elif row["net_ratio"] < max_churn_net_ratio:
            return "churner"
        else:
            return "neutral"

    df["role"] = df.apply(classify, axis=1)
    return df


def compute_signal(
    df: pd.DataFrame,
    top_n: int = TOP_N_FOR_SIGNAL,
    acc_signal_pct: float = ACC_SIGNAL_PCT,
    dist_signal_pct: float = DIST_SIGNAL_PCT
):
    """Generate simple bandar signal based on top accumulators/distributors."""
    market_net = df["net_val"].sum()
    total_activity = df["activity_val"].sum() or 1  # avoid division by zero

    accumulators = df[df["role"] == "strong_accumulator"].sort_values(
        "net_val", ascending=False
    )
    distributors = df[df["role"] == "strong_distributor"].sort_values(
        "net_val"
    )

    top_acc = accumulators.head(top_n)["net_val"].sum()
    top_dist = distributors.head(top_n)["net_val"].sum()

    acc_strength = top_acc / total_activity * 100
    dist_strength = abs(top_dist) / total_activity * 100

    # Basic rules
    signal = "WAIT"
    severity = "neutral"
    reasons = []

    if (market_net > 0) and (acc_strength >= acc_signal_pct):
        signal = "BULLISH_ACCUMULATION"
        severity = "bullish"
        reasons.append(
            f"Top {top_n} accumulators menguasai {acc_strength:.1f}% nilai transaksi dengan net positif."
        )
    elif (market_net < 0) and (dist_strength >= dist_signal_pct):
        signal = "BEARISH_DISTRIBUTION"
        severity = "bearish"
        reasons.append(
            f"Top {top_n} distributors menguasai {dist_strength:.1f}% nilai transaksi dengan net negatif."
        )
    else:
        severity = "neutral"
        reasons.append(
            "Net flow belum didominasi pihak tertentu. Arah bandar belum jelas (wait & see)."
        )

    reasons.append(f"Market net value: {market_net:,.0f}.")

    return {
        "signal": signal,
        "severity": severity,
        "reasons": " ".join(reasons),
        "market_net": market_net,
        "acc_strength": acc_strength,
        "dist_strength": dist_strength,
    }


# ============ FORMAT HELPER ============

def format_short(num) -> str:
    """Format large numbers into K / M / B / T style."""
    if pd.isna(num):
        return "-"
    num = float(num)
    abs_num = abs(num)

    if abs_num >= 1e12:
        return f"{num/1e12:.2f}T"
    elif abs_num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif abs_num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif abs_num >= 1e3:
        return f"{num/1e3:.0f}K"
    else:
        return f"{num:.0f}"


# ============ STREAMLIT UI ============

def main():
    st.set_page_config(page_title="Bandar Tracker", layout="wide")
    st.title("📊 Bandar Tracker – Broker Summary Analyzer")

    st.sidebar.header("Data Source")

    # Option 1: File uploader (untuk online / user lain)
    uploaded_file = st.sidebar.file_uploader(
        "Upload broker summary CSV (format: CUANToBroker)",
        type=["csv", "txt"]
    )

    # Option 2: Auto load latest from data/ (untuk pemakaian lokal sendiri)
    latest_file = None
    if uploaded_file is None:
        latest_file = find_latest_file()
        if latest_file:
            st.sidebar.info(f"Using latest local file: `{latest_file.name}`")
        else:
            st.sidebar.warning("No uploaded file and no local file found in `data/` folder.")

    if uploaded_file is None and latest_file is None:
        st.stop()

    # Load data
    try:
        df_raw = load_broker_csv(uploaded_file if uploaded_file is not None else latest_file)
    except Exception as e:
        st.error(f"Failed to load file: {e}")
        st.stop()

    with st.sidebar.expander("Rule yang dipakai (default)", expanded=False):
        st.write(f"- Strong acc/dist: ≥ {ACC_THRESHOLD_RATIO*100:.1f}% dari max |net|")
        st.write(f"- Major broker: activity share ≥ {MIN_SHARE_PCT:.1f}%")
        st.write(f"- Churner: |net|/activity < {MAX_CHURN_NET_RATIO*100:.1f}%")
        st.write(
            f"- Sinyal bullish/bearish: Top {TOP_N_FOR_SIGNAL} broker "
            f"menguasai ≥ {ACC_SIGNAL_PCT:.0f}% / {DIST_SIGNAL_PCT:.0f}% aktivitas."
        )

    # Compute metrics & roles
    df = enrich_broker_metrics(df_raw)
    df = classify_roles(df)

    # Signal
    signal_info = compute_signal(df)

    # ====== SIGNAL HEADER ======
    st.subheader("🎯 Bandar Signal")

    if signal_info["severity"] == "bullish":
        st.markdown("### 🟢 Bandar Accumulating (Bias Bullish)")
    elif signal_info["severity"] == "bearish":
        st.markdown("### 🔴 Bandar Distributing (Bias Bearish)")
    else:
        st.markdown("### 🟡 No Clear Direction (Wait)")

    st.write(signal_info["reasons"])

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric("Market Net Value", format_short(signal_info["market_net"]))
    with col_m2:
        st.metric("Top Acc Strength (%)", f"{signal_info['acc_strength']:.2f}")
    with col_m3:
        st.metric("Top Dist Strength (%)", f"{signal_info['dist_strength']:.2f}")

    st.markdown("---")

    # ====== TABLES: ACCUMULATORS / DISTRIBUTORS / CHURNERS ======
    st.subheader("Broker Roles")

    df_display = df.copy()

    # Format angka ke bentuk pendek
    df_display["net_val_fmt"] = df_display["net_val"].map(format_short)
    df_display["activity_share_pct_fmt"] = df_display["activity_share_pct"].map(
        lambda x: f"{x:.2f}%"
    )
    df_display["net_ratio_pct_fmt"] = df_display["net_ratio"].map(
        lambda x: f"{x*100:.2f}%"
    )

    # Strong Accumulators
    st.markdown("#### 🟢 Strong Accumulators")
    acc = df_display[df_display["role"] == "strong_accumulator"].sort_values(
        "net_val", ascending=False
    )
    st.dataframe(
        acc[["buyer_broker", "net_val_fmt", "buy_avg", "activity_share_pct_fmt"]],
        use_container_width=True,
    )

    # Strong Distributors
    st.markdown("#### 🔴 Strong Distributors")
    dist = df_display[df_display["role"] == "strong_distributor"].sort_values(
        "net_val"
    )
    st.dataframe(
        dist[["seller_broker", "net_val_fmt", "sell_avg", "activity_share_pct_fmt"]],
        use_container_width=True,
    )

    # Churners
    st.markdown("#### 🔁 Churners (Tukar Barang / Market Making)")
    churn = df_display[df_display["role"] == "churner"].sort_values(
        "activity_val", ascending=False
    )
    st.dataframe(
        churn[["buyer_broker", "net_val_fmt", "buy_avg", "sell_avg",
               "activity_share_pct_fmt", "net_ratio_pct_fmt"]],
        use_container_width=True,
    )

    # Penjelasan kolom
    st.markdown("##### ℹ️ Penjelasan Kolom Penting")
    st.markdown(
        """
- **net_val_fmt**: Total *net* broker = nilai beli − nilai jual.  
  - Positif → broker **akumulasi** (lebih banyak beli).  
  - Negatif → broker **distribusi** (lebih banyak jual).

- **buy_avg**: Harga rata-rata broker saat melakukan *pembelian* (rata-rata dari semua transaksinya).  
- **sell_avg**: Harga rata-rata broker saat melakukan *penjualan*.

- **activity_share_pct_fmt**: Persentase nilai transaksi broker (beli + jual) dibanding **total nilai transaksi** saham tersebut.  
  - Contoh: 12% artinya broker itu menguasai 12% dari semua uang yang berpindah di saham ini pada periode yang dipilih.

- **net_ratio_pct_fmt**: Perbandingan besar net terhadap total aktivitas broker.  
  - Rumus: `|net| / (buy + sell)` dalam persen.  
  - Semakin **kecil** angkanya → broker makin mirip **tukar barang / market maker** (banyak transaksi tapi net kecil).
        """
    )

    # ====== RINGKASAN AKHIR ======
    st.subheader("📌 Ringkasan Bandar untuk Saham Ini")

    top_acc_names = acc["buyer_broker"].head(3).tolist()
    top_dist_names = dist["seller_broker"].head(3).tolist()

    if signal_info["severity"] == "bullish":
        st.write(
            f"Saham ini cenderung **DIKUMPULKAN** bandar (bias bullish). "
            f"Broker utama yang banyak akumulasi: {', '.join(top_acc_names) if top_acc_names else '-'}."
        )
    elif signal_info["severity"] == "bearish":
        st.write(
            f"Saham ini cenderung **DIDISTRIBUSI** bandar (bias bearish). "
            f"Broker utama yang banyak distribusi: {', '.join(top_dist_names) if top_dist_names else '-'}."
        )
    else:
        st.write(
            "Belum ada pola akumulasi atau distribusi kuat. "
            "Pergerakan bandar masih belum jelas (wait & see)."
        )

    st.markdown("---")
    st.caption(
        "Catatan: Analisis ini berdasarkan broker summary (bukan data transaksi per deal). "
        "Gunakan sebagai alat bantu membaca akumulasi/distribusi, bukan jaminan profit."
    )


if __name__ == "__main__":
    main()
