
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "transferiq_dataset_v2.csv"

PREDICTIONS_PATH = (
    ROOT / "models" / "transferiq_v2_model_a_test_predictions.csv"
)

COMPARISON_PATH = (
    ROOT / "models" / "transferiq_v2_model_comparison.csv"
)

SEGMENT_PATH = (
    ROOT / "models" / "transferiq_v2_segment_evaluation.csv"
)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TransferIQ | Football Analytics",
    page_icon="⚽",
    layout="wide"
)


# ============================================================
# TRANSFERIQ — GLOBAL DESIGN SYSTEM
# ============================================================


st.markdown(
    """
    <style>

    :root {
        --ti-bg: #080F0C;
        --ti-sidebar: #0D1813;
        --ti-card: #122019;
        --ti-card-raised: #17271F;
        --ti-border: #263B30;
        --ti-border-strong: #355443;
        --ti-green: #35C982;
        --ti-green-bright: #75E6AC;
        --ti-text: #F2F7F3;
        --ti-muted: #9BAFA3;
    }

    /* ---------- APP BACKGROUND ---------- */

    html, body {
        background: var(--ti-bg) !important;
        color: var(--ti-text);
    }

    [data-testid="stApp"] {
        background: var(--ti-bg) !important;
        min-height: 100vh !important;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(
                ellipse at 72% 0%,
                rgba(53, 201, 130, 0.07),
                transparent 40%
            ),
            var(--ti-bg) !important;

        min-height: 100vh !important;
        height: auto !important;
    }

    /* Let Streamlit manage its own scrolling.
       Do not apply fixed heights or overflow clipping. */

    [data-testid="stMain"] {
        min-height: 100vh !important;
        background: transparent !important;
    }

    [data-testid="stMainBlockContainer"],
    .main .block-container,
    .block-container {
        width: 100% !important;
        max-width: 1600px !important;
        box-sizing: border-box !important;
        padding: 1.2rem 1.6rem 2.5rem !important;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 15, 12, 0.9) !important;
    }

    [data-testid="stToolbar"] {
        right: 1.5rem;
    }

    /* ---------- SIDEBAR ---------- */

    [data-testid="stSidebar"] {
        min-width: 220px !important;
        max-width: 220px !important;
        width: 220px !important;

        background: linear-gradient(
            180deg,
            #0E1A14 0%,
            #0B1510 100%
        ) !important;

        border-right: 1px solid var(--ti-border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem;
    }

    [data-testid="stSidebar"] h1 {
        color: var(--ti-green-bright) !important;
        font-weight: 850;
        letter-spacing: -1px;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #B5C7BB;
    }

    [data-testid="stSidebar"] hr {
        border-color: var(--ti-border);
    }

    /* ---------- PAGE SURFACES ---------- */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(23,39,31,0.82), rgba(14,25,19,0.88));
        border-color: var(--ti-border) !important;
        border-radius: 14px !important;
    }

    [data-testid="stMarkdownContainer"] a {
        color: var(--ti-green-bright) !important;
    }

    [data-testid="stProgressBar"] > div > div {
        background: var(--ti-green) !important;
    }

    /* ---------- TYPOGRAPHY ---------- */

    h1, h2, h3, h4 {
        color: var(--ti-text) !important;
        letter-spacing: -0.035em;
    }

    h1 {
        font-size: 2.15rem !important;
        font-weight: 850 !important;
        letter-spacing: -0.05em;
    }

    h2 {
        font-size: 1.45rem !important;
        font-weight: 780 !important;
    }

    h3 {
        font-size: 1.15rem !important;
        font-weight: 720 !important;
    }

    p, li {
        color: #C2D0C7;
        font-size: 0.92rem;
        line-height: 1.55;
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--ti-muted);
        font-size: 0.8rem;
    }

    /* ---------- METRIC CARDS ---------- */

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            #17271F 0%,
            #101B15 100%
        ) !important;

        border: 1px solid var(--ti-border);
        border-radius: 12px;
        padding: 12px 15px !important;
        min-height: 82px !important;
        box-shadow: 0 5px 18px rgba(0, 0, 0, 0.12);
        transition: border-color 0.18s ease,
                    transform 0.18s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(53, 201, 130, 0.7);
    }

    [data-testid="stMetricLabel"] {
        color: var(--ti-muted) !important;
        font-size: 0.78rem !important;
        font-weight: 650;
    }

    [data-testid="stMetricValue"] {
        color: var(--ti-text) !important;
        font-size: 1.45rem !important;
        font-weight: 850;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.75rem !important;
        font-weight: 700;
    }

    /* ---------- BUTTONS ---------- */

    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {
        background: var(--ti-green) !important;
        color: #06120B !important;
        border: 1px solid var(--ti-green) !important;
        border-radius: 9px;
        padding: 0.55rem 1rem;
        font-weight: 750;
        transition: all 0.18s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: var(--ti-green-bright) !important;
        border-color: var(--ti-green-bright) !important;
        transform: translateY(-1px);
    }

    /* ---------- INPUTS ---------- */

    [data-baseweb="input"],
    [data-baseweb="select"],
    [data-baseweb="textarea"] {
        background: #14221A;
        border-radius: 9px;
        border-color: var(--ti-border) !important;
    }

    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        color: var(--ti-text);
    }

    [data-baseweb="select"] > div {
        background: #14221A;
    }

    [data-testid="stSlider"] [role="slider"] {
        border-color: var(--ti-green);
    }

    /* ---------- SIDEBAR NAVIGATION ---------- */

    [data-testid="stSidebar"] [data-testid="stRadio"] input {
        display: none !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    label > div:first-child {
        display: none !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 5px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 9px;
        padding: 5px 8px !important;
        font-size: 0.88rem !important;
        transition: background 0.18s ease,
                    border-color 0.18s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    label:hover {
        background: #17281F;
        border-color: var(--ti-border);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    label:has(input:checked) {
        background: #173A29 !important;
        border: 1px solid #2D9B65 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"]
    label:has(input:checked) p {
        color: var(--ti-green-bright) !important;
        font-weight: 800;
    }

    /* ---------- TABLES ---------- */

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--ti-border);
        border-radius: 10px;
    }

    [data-testid="stDataFrame"] {
        background: #101A14;
    }

    /* ---------- ALERTS AND EXPANDERS ---------- */

    [data-testid="stAlert"] {
        border-radius: 10px;
        border: 1px solid var(--ti-border);
    }

    [data-testid="stAlert"] p {
        color: var(--ti-text);
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--ti-border);
        border-radius: 10px;
        background: #101A14;
    }

    /* ---------- TABS AND CHARTS ---------- */

    [data-baseweb="tab-list"] {
        gap: 8px;
    }

    [data-baseweb="tab"] {
        color: var(--ti-muted);
    }

    [aria-selected="true"][data-baseweb="tab"] {
        color: var(--ti-green-bright) !important;
        border-bottom-color: var(--ti-green) !important;
    }

    [data-testid="stVegaLiteChart"],
    [data-testid="stPlotlyChart"],
    [data-testid="stArrowVegaLiteChart"] {
        border-radius: 10px;
    }

    /* ---------- DIVIDERS ---------- */

    hr {
        border-color: var(--ti-border);
        margin: 1.4rem 0 !important;
    }

    /* ---------- CUSTOM TRANSFERIQ SIDEBAR ELEMENTS ---------- */

    .ti-brand {
        padding: 6px 3px 13px;
        border-bottom: 1px solid var(--ti-border);
        margin-bottom: 13px;
    }

    .ti-brand-name {
        color: var(--ti-green-bright);
        font-size: 22px;
        font-weight: 900;
        letter-spacing: -1.1px;
        margin: 0;
    }

    .ti-brand-subtitle {
        color: var(--ti-muted);
        font-size: 10px;
        font-weight: 650;
        letter-spacing: 1.25px;
        margin-top: 6px;
    }

    .ti-nav-heading {
        color: var(--ti-green-bright);
        font-size: 10px;
        font-weight: 850;
        letter-spacing: 1.6px;
        text-transform: uppercase;
        margin: 5px 0 7px 3px;
    }

    .ti-sidebar-info {
        background: linear-gradient(
            145deg,
            #17271F,
            #101A14
        );
        border: 1px solid var(--ti-border-strong);
        border-radius: 12px;
        padding: 11px;
        margin-top: 14px;
    }

    .ti-sidebar-label {
        color: var(--ti-green-bright);
        font-size: 9px;
        font-weight: 850;
        letter-spacing: 1.3px;
        margin: 0 0 6px;
    }

    .ti-sidebar-value {
        color: var(--ti-text);
        font-size: 13px;
        font-weight: 650;
        margin: 0 0 15px;
        line-height: 1.45;
    }

    .ti-sidebar-separator {
        border-top: 1px solid var(--ti-border);
        margin: 12px 0;
    }

    .ti-sidebar-footer {
        color: #82968A;
        font-size: 10px;
        line-height: 1.65;
        margin-top: 18px;
    }

    /* ---------- SMALLER SCREENS ---------- */

    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"],
        .main .block-container,
        .block-container {
            padding: 1rem 0.85rem 2rem !important;
        }

        [data-testid="stSidebar"] {
            min-width: 0 !important;
            max-width: 100% !important;
            width: auto !important;
        }

        .main h1 {
            font-size: 1.75rem !important;
        }

        [data-testid="stMetric"] {
            padding: 10px !important;
            min-height: 76px !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)




# ============================================================
# 3. LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    comparison = pd.read_csv(COMPARISON_PATH)

    segments = pd.read_csv(SEGMENT_PATH)

    df["valuation_date"] = pd.to_datetime(
        df["valuation_date"]
    )

    predictions["valuation_date"] = pd.to_datetime(
        predictions["valuation_date"]
    )

    keys = [
        "player_id",
        "valuation_date",
        "competition_id"
    ]

    df = df.merge(
        predictions[
            keys + [
                "predicted_value_raw_eur",
                "predicted_value_calibrated_eur"
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    return df, predictions, comparison, segments


try:

    df, predictions, comparison, segments = load_data()

except FileNotFoundError as error:

    st.error(f"Required project file not found: {error}")
    st.stop()

except Exception as error:

    st.error(f"Could not load TransferIQ data: {error}")
    st.stop()


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def euro(value):

    if pd.isna(value):
        return "N/A"

    value = float(value)

    if abs(value) >= 1_000_000:
        return f"€{value / 1_000_000:.2f}M"

    if abs(value) >= 1_000:
        return f"€{value / 1_000:.1f}K"

    return f"€{value:,.0f}"


def metric_row(data):

    return {
        "MAE": euro(data["MAE"]),
        "RMSE": euro(data["RMSE"]),
        "R²": f"{data['R2']:.4f}",
        "Bias": euro(data["Bias"])
    }


def player_label(row):

    return f"{row['player_name']} (ID: {row['player_id']})"



# ============================================================
# 5. SIDEBAR — TRANSFERIQ BRANDING
# ============================================================


# BRAND HEADER

st.sidebar.markdown(
    """
    <div class="ti-brand">
        <div class="ti-brand-name">
            ⚽ TransferIQ
        </div>
        <div class="ti-brand-subtitle">
            FOOTBALL MARKET INTELLIGENCE
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# NAVIGATION HEADING

st.sidebar.markdown(
    '<div class="ti-nav-heading">Workspace</div>',
    unsafe_allow_html=True,
)


# PAGE NAVIGATION

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Player Explorer",
        "Player Comparison",
        "Undervalued Player Discovery",
        "Valuation Analysis",
        "League Analysis",
        "Market Segments"
    ],
    label_visibility="collapsed"
)





# MODEL INFORMATION — BRANDED SIDEBAR PANEL

st.sidebar.markdown(
    """
    <div class="ti-sidebar-info">
        <div class="ti-sidebar-label">ACTIVE MODEL</div>
        <div class="ti-sidebar-value">TransferIQ V2 Model A</div>
        <div class="ti-sidebar-separator"></div>
        <div class="ti-sidebar-label">PREDICTION TYPE</div>
        <div class="ti-sidebar-value">Uncalibrated model output</div>
        <div class="ti-sidebar-separator"></div>
        <div class="ti-sidebar-label">COVERAGE</div>
        <div class="ti-sidebar-value" style="margin-bottom:0;">Five European leagues</div>
    </div>
    <div class="ti-sidebar-footer">
        TransferIQ V2 · Historical market-value research<br>
        Predictions are estimates, not official valuations.
    </div>
    """,
    unsafe_allow_html=True,
)






# ============================================================
# 6. OVERVIEW
# ============================================================

if page == "Overview":

    # --------------------------------------------------------
    # PAGE HEADER
    # --------------------------------------------------------

    st.title("⚽ TransferIQ")

    st.markdown(
        "##### Football Market Intelligence"
    )

    st.caption(
        "Player market-value estimation, historical analytics "
        "and data-driven scouting."
    )

    st.info(
        "TransferIQ analyses historical Transfermarkt valuation "
        "snapshots. Predictions are historical estimates, not "
        "live market valuations or official transfer fees."
    )

    # --------------------------------------------------------
    # MODEL EVALUATION DATA
    # --------------------------------------------------------

    evaluation = df.loc[
        df["predicted_value_raw_eur"].notna()
    ].copy()

    evaluation["market_value_eur"] = pd.to_numeric(
        evaluation["market_value_eur"],
        errors="coerce",
    )

    evaluation["predicted_value_raw_eur"] = pd.to_numeric(
        evaluation["predicted_value_raw_eur"],
        errors="coerce",
    )

    evaluation = evaluation.dropna(
        subset=[
            "market_value_eur",
            "predicted_value_raw_eur",
        ]
    )

    if evaluation.empty:
        st.error(
            "No valid held-out test predictions are available."
        )
        st.stop()

    test_start = evaluation["valuation_date"].min().date()
    test_end = evaluation["valuation_date"].max().date()

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    st.divider()

    st.subheader("Model Information")

    with st.container(border=True):

        info_col1, info_col2 = st.columns(2)

        info_col1.metric(
            "ACTIVE MODEL",
            "TransferIQ V2 Model A",
        )

        info_col2.metric(
            "PREDICTION TYPE",
            "Uncalibrated",
        )

        st.caption(
            f"Evaluation period: {test_start:%d %b %Y} "
            f"— {test_end:%d %b %Y}  |  "
            f"{len(evaluation):,} held-out observations"
        )

    # --------------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------------

    st.divider()

    st.subheader("Dataset Overview")

    total_players = df["player_id"].nunique()
    total_rows = len(df)
    total_leagues = df["league"].nunique()

    with st.container(border=True):

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Unique Players",
            f"{total_players:,}",
        )

        col2.metric(
            "Historical Snapshots",
            f"{total_rows:,}",
        )

        col3.metric(
            "Leagues",
            f"{total_leagues}",
        )

        col4.metric(
            "Test Observations",
            f"{len(evaluation):,}",
        )

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    st.divider()

    st.subheader("Model Performance")

    actual = evaluation["market_value_eur"]
    predicted = evaluation["predicted_value_raw_eur"]

    mae = (actual - predicted).abs().mean()

    rmse = (
        ((actual - predicted) ** 2).mean()
    ) ** 0.5

    total_sum_squares = (
        (actual - actual.mean()) ** 2
    ).sum()

    residual_sum_squares = (
        (actual - predicted) ** 2
    ).sum()

    r2 = (
        1 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0
        else float("nan")
    )

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mean Absolute Error",
            euro(mae),
            help="Average absolute difference between predictions and recorded values.",
        )

        col2.metric(
            "Root Mean Squared Error",
            euro(rmse),
            help="Penalizes larger prediction errors more heavily.",
        )

        col3.metric(
            "R² Score",
            f"{r2:.4f}",
            help="Measures explained variation relative to predicting the test-set mean.",
        )

    st.caption(
        "MAE measures average absolute prediction error. "
        "RMSE gives greater weight to larger errors. "
        "R² measures how much variation in recorded market "
        "values is explained by the model; it is not prediction accuracy."
    )

    # --------------------------------------------------------
    # PERSISTENCE BASELINE
    # --------------------------------------------------------

    st.divider()

    st.subheader("Benchmark Comparison")

    st.markdown(
        "How does TransferIQ perform against a simple "
        "persistence baseline?"
    )

    st.caption(
        "The baseline estimates a player's value using their "
        "previous recorded market valuation."
    )

    if "previous_market_value_eur" in evaluation.columns:

        previous_value = pd.to_numeric(
            evaluation["previous_market_value_eur"],
            errors="coerce",
        )

        missing_previous = int(previous_value.isna().sum())

        baseline_prediction = previous_value.fillna(
            1_000_000
        )

        baseline_mae = (
            actual - baseline_prediction
        ).abs().mean()

        improvement = (
            (baseline_mae - mae) / baseline_mae * 100
            if baseline_mae > 0
            else float("nan")
        )

        with st.container(border=True):

            baseline_col1, baseline_col2, baseline_col3 = (
                st.columns(3)
            )

            baseline_col1.metric(
                "TransferIQ Model A",
                euro(mae),
            )

            baseline_col2.metric(
                "Persistence Baseline",
                euro(baseline_mae),
            )

            baseline_col3.metric(
                "MAE Improvement",
                f"{improvement:.2f}%",
                delta=f"{improvement:.2f}%",
            )

        st.caption(
            f"Both methods use the same {len(evaluation):,} "
            f"test observations. The persistence baseline uses "
            f"a €1M fallback for {missing_previous:,} observations "
            f"without a previous recorded valuation."
        )

        if improvement > 0:

            st.success(
                f"TransferIQ achieved a {improvement:.2f}% "
                "lower MAE than the persistence baseline."
            )

        elif improvement < 0:

            st.warning(
                "The persistence baseline achieved a lower "
                "MAE than TransferIQ."
            )

        else:

            st.info(
                "Both methods achieved the same MAE."
            )

    else:

        st.warning(
            "Previous valuation data is unavailable. "
            "The persistence comparison cannot be calculated."
        )

    # --------------------------------------------------------
    # HISTORICAL LEAGUE COVERAGE
    # --------------------------------------------------------

    st.divider()

    st.subheader("Historical Dataset Coverage")

    st.caption(
        "Distribution of historical valuation observations "
        "across the five European leagues."
    )

    league_counts = (
        df["league"]
        .value_counts()
        .rename_axis("League")
        .reset_index(name="Snapshots")
    )

    with st.container(border=True):

        st.bar_chart(
            league_counts.set_index("League"),
            y="Snapshots",
            x_label="League",
            y_label="Historical snapshots",
        )

    # --------------------------------------------------------
    # MARKET VALUE DISTRIBUTION
    # --------------------------------------------------------

    st.divider()

    st.subheader("Market Value by League")

    st.caption(
        "Median recorded player market value across each league."
    )

    median_values = (
        df.groupby("league")["market_value_eur"]
        .median()
        .sort_values(ascending=False)
    )

    with st.container(border=True):

        st.bar_chart(
            median_values,
            x_label="League",
            y_label="Median market value (€)",
        )

    st.caption(
        "These figures describe historical dataset observations. "
        "They do not represent current league-wide market values."
    )





# ============================================================
# 7. PLAYER EXPLORER
# ============================================================

elif page == "Player Explorer":

    st.title("Player Explorer")

    st.write(
        "Search for a footballer and explore their historical "
        "market valuations, TransferIQ estimates, and performance."
    )

    st.info(
        "Player information is based on historical valuation "
        "snapshots. TransferIQ estimates are available only for "
        "the held-out test period."
    )

    # --------------------------------------------------------
    # A. PLAYER SEARCH
    # --------------------------------------------------------

    player_catalog = (
        df[["player_id", "player_name"]]
        .dropna(subset=["player_id", "player_name"])
        .drop_duplicates(subset=["player_id"])
        .sort_values("player_name")
        .reset_index(drop=True)
    )

    search = st.text_input(
        "Search player",
        placeholder="Enter a player's name...",
        key="player_search",
    ).strip()

    if not search:

        st.info(
            "Enter a player name to search the TransferIQ database."
        )

    else:

        filtered_players = player_catalog.loc[
            player_catalog["player_name"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                regex=False,
                na=False,
            )
        ].copy()

        if filtered_players.empty:

            st.warning(
                f"No players found matching '{search}'. "
                "Try a different spelling or a shorter search."
            )

        else:

            if len(filtered_players) > 200:

                st.caption(
                    f"{len(filtered_players):,} matches found. "
                    "Showing the first 200 alphabetically."
                )

                filtered_players = filtered_players.head(200)

            player_lookup = dict(
                zip(
                    filtered_players["player_id"],
                    filtered_players["player_name"].astype(str),
                )
            )

            selected_player_id = st.selectbox(
                "Select player",
                options=filtered_players["player_id"].tolist(),
                format_func=lambda player_id: (
                    f"{player_lookup[player_id]} "
                    f"(ID: {player_id})"
                ),
                key="selected_player_id",
            )

            # ------------------------------------------------
            # B. LOAD PLAYER HISTORY
            # ------------------------------------------------

            player = df.loc[
                df["player_id"] == selected_player_id
            ].copy()

            sort_columns = ["valuation_date"]

            if "competition_id" in player.columns:
                sort_columns.append("competition_id")

            player = player.sort_values(sort_columns)

            if player.empty:

                st.error(
                    "No historical records were found for this player."
                )

            else:

                latest = player.iloc[-1]
                earliest = player.iloc[0]

                player_name = str(latest["player_name"])

                st.divider()

                st.subheader(player_name)

                st.caption(
                    f"Player ID: {selected_player_id}"
                )

                # ------------------------------------------------
                # C. PREPARE NUMERIC VALUES
                # ------------------------------------------------

                player["market_value_eur"] = pd.to_numeric(
                    player["market_value_eur"],
                    errors="coerce",
                )

                player["predicted_value_raw_eur"] = pd.to_numeric(
                    player["predicted_value_raw_eur"],
                    errors="coerce",
                )

                latest = player.iloc[-1]
                earliest = player.iloc[0]

                latest_recorded_value = latest.get(
                    "market_value_eur"
                )

                latest_prediction = latest.get(
                    "predicted_value_raw_eur"
                )

                first_recorded_value = earliest.get(
                    "market_value_eur"
                )

                # ------------------------------------------------
                # D. PLAYER SUMMARY
                # ------------------------------------------------

                st.subheader("Player Overview")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Latest Recorded Value",
                    euro(latest_recorded_value),
                )

                col2.metric(
                    "TransferIQ Estimate",
                    euro(latest_prediction),
                )

                col3.metric(
                    "Historical Snapshots",
                    f"{len(player):,}",
                )

                if (
                    pd.notna(first_recorded_value)
                    and pd.notna(latest_recorded_value)
                    and first_recorded_value > 0
                ):

                    value_change = (
                        latest_recorded_value
                        - first_recorded_value
                    )

                    percentage_change = (
                        value_change / first_recorded_value * 100
                    )

                    col4.metric(
                        "Change Since First Snapshot",
                        euro(value_change),
                        delta=f"{percentage_change:+.1f}%",
                    )

                else:

                    col4.metric(
                        "Change Since First Snapshot",
                        "N/A",
                    )

                age_value = latest.get("age")
                position_value = latest.get("position")
                league_value = latest.get("league")

                metadata_col1, metadata_col2, metadata_col3 = (
                    st.columns(3)
                )

                metadata_col1.write(
                    f"**Age:** "
                    f"{int(age_value) if pd.notna(age_value) else 'N/A'}"
                )

                metadata_col2.write(
                    f"**Position:** "
                    f"{position_value if pd.notna(position_value) else 'N/A'}"
                )

                metadata_col3.write(
                    f"**League:** "
                    f"{league_value if pd.notna(league_value) else 'N/A'}"
                )

                first_date = player["valuation_date"].min()
                latest_date = player["valuation_date"].max()

                st.caption(
                    f"Historical coverage: "
                    f"{first_date:%d %b %Y} to "
                    f"{latest_date:%d %b %Y}."
                )

                
                
            # ------------------------------------------------
                # MARKET VALUE HISTORY
                # ------------------------------------------------
    
                st.subheader("Market Value History")
                st.caption(
                    "Historical recorded market valuations across the player's career."
                )
    
                import altair as alt
    
                value_history = player[
                    ["valuation_date", "market_value_eur"]
                ].copy()
    
                value_history["market_value_eur"] = pd.to_numeric(
                    value_history["market_value_eur"],
                    errors="coerce",
                )
    
                value_history = (
                    value_history
                    .dropna(subset=["valuation_date", "market_value_eur"])
                    .sort_values("valuation_date")
                )
    
                if value_history.empty:
                    st.info("No market-value history is available.")
                else:
                    value_chart = (
                        alt.Chart(value_history)
                        .mark_line(
                            point=alt.OverlayMarkDef(size=65),
                            strokeWidth=3,
                        )
                        .encode(
                            x=alt.X(
                                "valuation_date:T",
                                title="Valuation date",
                                axis=alt.Axis(
                                    format="%b %Y",
                                    tickCount=8,
                                    labelAngle=-30,
                                    grid=False,
                                ),
                            ),
                            y=alt.Y(
                                "market_value_eur:Q",
                                title="Recorded market value (€)",
                                scale=alt.Scale(zero=True),
                                axis=alt.Axis(format=",.0f"),
                            ),
                            tooltip=[
                                alt.Tooltip(
                                    "valuation_date:T",
                                    title="Valuation date",
                                    format="%d %B %Y",
                                ),
                                alt.Tooltip(
                                    "market_value_eur:Q",
                                    title="Market value",
                                    format=",.0f",
                                ),
                            ],
                        )
                        .properties(height=340)
                    )
    
                    st.altair_chart(
                        value_chart,
                        use_container_width=True,
                    )
    
                # ------------------------------------------------
                # PLAYER PERFORMANCE
                # ------------------------------------------------
    
                st.divider()
                st.subheader("Player Performance")
    
                st.caption(
                    "Football performance during the 90 days before each "
                    "historical valuation snapshot."
                )
    
                performance_fields = [
                    ("appearances_90d", "Appearances"),
                    ("goals_90d", "Goals"),
                    ("assists_90d", "Assists"),
                ]
    
                available_performance = [
                    (field, label)
                    for field, label in performance_fields
                    if field in player.columns
                ]
    
                if available_performance:
    
                    performance = player[
                        ["valuation_date"]
                        + [field for field, _ in available_performance]
                    ].copy()
    
                    for field, _ in available_performance:
                        performance[field] = pd.to_numeric(
                            performance[field],
                            errors="coerce",
                        )
    
                    performance = performance.dropna(
                        subset=["valuation_date"]
                    )
    
                    performance = performance.rename(
                        columns={
                            field: label
                            for field, label in available_performance
                        }
                    )
    
                    performance_long = performance.melt(
                        id_vars=["valuation_date"],
                        var_name="Metric",
                        value_name="Count",
                    ).dropna(subset=["Count"])
    
                    if not performance_long.empty:
    
                        performance_chart = (
                            alt.Chart(performance_long)
                            .mark_line(
                                point=alt.OverlayMarkDef(size=45),
                                strokeWidth=2,
                            )
                            .encode(
                                x=alt.X(
                                    "valuation_date:T",
                                    title="Valuation date",
                                    axis=alt.Axis(
                                        format="%b %Y",
                                        tickCount=8,
                                        labelAngle=-30,
                                        grid=False,
                                    ),
                                ),
                                y=alt.Y(
                                    "Count:Q",
                                    title="Count",
                                    scale=alt.Scale(zero=True),
                                ),
                                color=alt.Color(
                                    "Metric:N",
                                    title="Performance metric",
                                ),
                                tooltip=[
                                    alt.Tooltip("Metric:N"),
                                    alt.Tooltip(
                                        "valuation_date:T",
                                        title="Valuation date",
                                        format="%d %B %Y",
                                    ),
                                    alt.Tooltip("Count:Q", format=".0f"),
                                ],
                            )
                            .properties(height=300)
                        )
    
                        st.altair_chart(
                            performance_chart,
                            use_container_width=True,
                        )
    
                    else:
                        st.info("No performance observations are available.")
    
                else:
                    st.info("Performance statistics are not available.")
    
                # ------------------------------------------------
                # MINUTES PLAYED
                # ------------------------------------------------
    
                if "minutes_90d" in player.columns:
    
                    minutes = player[
                        ["valuation_date", "minutes_90d"]
                    ].copy()
    
                    minutes["minutes_90d"] = pd.to_numeric(
                        minutes["minutes_90d"],
                        errors="coerce",
                    )
    
                    minutes = (
                        minutes
                        .dropna(subset=["valuation_date", "minutes_90d"])
                        .sort_values("valuation_date")
                    )
    
                    st.markdown("#### Minutes Played (90 Days)")
    
                    if not minutes.empty:
    
                        minutes_chart = (
                            alt.Chart(minutes)
                            .mark_line(
                                point=alt.OverlayMarkDef(size=45),
                                strokeWidth=2,
                            )
                            .encode(
                                x=alt.X(
                                    "valuation_date:T",
                                    title="Valuation date",
                                    axis=alt.Axis(
                                        format="%b %Y",
                                        tickCount=8,
                                        labelAngle=-30,
                                        grid=False,
                                    ),
                                ),
                                y=alt.Y(
                                    "minutes_90d:Q",
                                    title="Minutes played",
                                    scale=alt.Scale(zero=True),
                                ),
                                tooltip=[
                                    alt.Tooltip(
                                        "valuation_date:T",
                                        title="Valuation date",
                                        format="%d %B %Y",
                                    ),
                                    alt.Tooltip(
                                        "minutes_90d:Q",
                                        title="Minutes played",
                                        format=",.0f",
                                    ),
                                ],
                            )
                            .properties(height=260)
                        )
    
                        st.altair_chart(
                            minutes_chart,
                            use_container_width=True,
                        )
    
                    else:
                        st.info("No minutes-played observations are available.")
    
    
    
                    # ------------------------------------------------
                # G. HISTORICAL SNAPSHOT TABLE
                # ------------------------------------------------
    
                st.divider()
    
                st.subheader("Historical Snapshot Records")
    
                display_columns = [
                    "valuation_date",
                    "league",
                    "position",
                    "market_value_eur",
                    "previous_market_value_eur",
                    "predicted_value_raw_eur",
                    "appearances_90d",
                    "goals_90d",
                    "assists_90d",
                    "minutes_90d",
                ]
    
                display_columns = [
                    column
                    for column in display_columns
                    if column in player.columns
                ]
    
                snapshot_table = player[
                    display_columns
                ].sort_values(
                    "valuation_date",
                    ascending=False,
                ).copy()
    
                snapshot_table["valuation_date"] = (
                    snapshot_table["valuation_date"]
                    .dt.strftime("%d %b %Y")
                )
    
                currency_columns = [
                    "market_value_eur",
                    "previous_market_value_eur",
                    "predicted_value_raw_eur",
                ]
    
                for column in currency_columns:
    
                    if column in snapshot_table.columns:
    
                        snapshot_table[column] = (
                            snapshot_table[column].map(euro)
                        )
    
                readable_headers = {
                    "valuation_date": "Valuation Date",
                    "league": "League",
                    "position": "Position",
                    "market_value_eur": "Recorded Value",
                    "previous_market_value_eur": "Previous Value",
                    "predicted_value_raw_eur": "TransferIQ Estimate",
                    "appearances_90d": "Appearances (90d)",
                    "goals_90d": "Goals (90d)",
                    "assists_90d": "Assists (90d)",
                    "minutes_90d": "Minutes (90d)",
                }
    
                snapshot_table = snapshot_table.rename(
                    columns=readable_headers
                )
    
                st.dataframe(
                    snapshot_table,
                    use_container_width=True,
                    hide_index=True,
                )
    
                # ------------------------------------------------
                # H. DOWNLOAD PLAYER HISTORY
                # ------------------------------------------------
    
                csv_data = player.to_csv(
                    index=False
                ).encode("utf-8")
    
                st.download_button(
                    "Download Player History (CSV)",
                    data=csv_data,
                    file_name=(
                        f"transferiq_player_{selected_player_id}_history.csv"
                    ),
                    mime="text/csv",
                )
    
                st.caption(
                    "All information is historical. Recorded market "
                    "values are not transfer fees, and TransferIQ "
                    "estimates are not live valuations."
                )





# ============================================================
# 8. PLAYER COMPARISON — ENHANCED VERSION
# ============================================================

elif page == "Player Comparison":

    import altair as alt
    import json
    import re
    import unicodedata
    from urllib.parse import urlencode
    from urllib.request import Request, urlopen

    st.title("Player Comparison")

    st.write(
        "Compare two footballers through their player profiles, "
        "market valuations, recent performances and TransferIQ estimates."
    )

    st.info(
        "Each player is represented by their latest available historical "
        "snapshot. Snapshot dates may differ, so comparisons should be "
        "interpreted in their historical context."
    )

    # --------------------------------------------------------
    # A. PLAYER PHOTO LOOKUP
    # --------------------------------------------------------

    def normalize_name(name):

        name = unicodedata.normalize("NFKD", str(name))
        name = "".join(
            character for character in name
            if not unicodedata.combining(character)
        )

        return re.sub(
            r"[^a-z0-9 ]",
            "",
            name.lower()
        ).split()

    @st.cache_data(ttl=86400, show_spinner=False)
    def get_player_photo(player_name):

        """
        Search Wikipedia for a matching player article thumbnail.

        Returns None when no sufficiently close article match
        or usable thumbnail is found.
        """

        try:

            parameters = {
                "action": "query",
                "generator": "search",
                "gsrsearch": f'"{player_name}" footballer',
                "gsrnamespace": 0,
                "gsrlimit": 8,
                "prop": "pageimages",
                "piprop": "thumbnail",
                "pithumbsize": 600,
                "format": "json",
            }

            url = (
                "https://en.wikipedia.org/w/api.php?"
                + urlencode(parameters)
            )

            request = Request(
                url,
                headers={
                    "User-Agent": "TransferIQ/1.0 (football analytics dashboard)"
                },
            )

            with urlopen(request, timeout=5) as response:
                result = json.loads(response.read().decode("utf-8"))

            pages = result.get("query", {}).get("pages", {})

            player_tokens = set(normalize_name(player_name))

            if not player_tokens:
                return None

            for page in sorted(
                pages.values(),
                key=lambda item: item.get("index", 999),
            ):

                title_tokens = set(
                    normalize_name(page.get("title", ""))
                )

                # Require the player's name tokens to appear
                # in the article title to reduce wrong matches.
                if not player_tokens.issubset(title_tokens):
                    continue

                thumbnail = page.get("thumbnail", {}).get("source")

                if thumbnail:
                    return thumbnail

        except Exception:
            return None

        return None

    # --------------------------------------------------------
    # B. PLAYER SELECTION
    # --------------------------------------------------------

    comparison_catalog = (
        df[["player_id", "player_name"]]
        .dropna(subset=["player_id", "player_name"])
        .drop_duplicates(subset=["player_id"])
        .sort_values("player_name")
        .reset_index(drop=True)
    )

    comparison_lookup = dict(
        zip(
            comparison_catalog["player_id"],
            comparison_catalog["player_name"].astype(str),
        )
    )

    comparison_ids = comparison_catalog["player_id"].tolist()

    if len(comparison_ids) < 2:

        st.warning("At least two players are required for comparison.")

    else:

        select_col1, select_col2 = st.columns(2)

        with select_col1:

            player_one_id = st.selectbox(
                "First player",
                options=comparison_ids,
                format_func=lambda player_id: (
                    f"{comparison_lookup[player_id]} (ID: {player_id})"
                ),
                key="comparison_player_one",
            )

        second_player_options = [
            player_id
            for player_id in comparison_ids
            if player_id != player_one_id
        ]

        with select_col2:

            player_two_id = st.selectbox(
                "Second player",
                options=second_player_options,
                format_func=lambda player_id: (
                    f"{comparison_lookup[player_id]} (ID: {player_id})"
                ),
                key="comparison_player_two",
            )

        # ----------------------------------------------------
        # C. GET PLAYER HISTORIES
        # ----------------------------------------------------

        player_one_history = (
            df.loc[df["player_id"] == player_one_id]
            .sort_values(["valuation_date", "competition_id"])
            .copy()
        )

        player_two_history = (
            df.loc[df["player_id"] == player_two_id]
            .sort_values(["valuation_date", "competition_id"])
            .copy()
        )

        if player_one_history.empty or player_two_history.empty:

            st.error("Historical records could not be found.")

        else:

            player_one_latest = player_one_history.iloc[-1]
            player_two_latest = player_two_history.iloc[-1]

            name_one = str(player_one_latest["player_name"])
            name_two = str(player_two_latest["player_name"])

            label_one = f"{name_one} (ID: {player_one_id})"
            label_two = f"{name_two} (ID: {player_two_id})"

            # Convert numerical values safely.
            value_one = pd.to_numeric(
                player_one_latest.get("market_value_eur"),
                errors="coerce",
            )

            value_two = pd.to_numeric(
                player_two_latest.get("market_value_eur"),
                errors="coerce",
            )

            estimate_one = pd.to_numeric(
                player_one_latest.get("predicted_value_raw_eur"),
                errors="coerce",
            )

            estimate_two = pd.to_numeric(
                player_two_latest.get("predicted_value_raw_eur"),
                errors="coerce",
            )

            # ------------------------------------------------
            # D. PLAYER PROFILE CARDS WITH PHOTOS
            # ------------------------------------------------

            st.divider()
            st.subheader("Player Profiles")

            with st.spinner("Finding player photos..."):

                photo_one = get_player_photo(name_one)
                photo_two = get_player_photo(name_two)

            profile_col1, profile_col2 = st.columns(2)

            def display_player_profile(
                column,
                player,
                player_id,
                photo,
            ):

                with column:

                    with st.container(border=True):

                        st.markdown(f"### {player['player_name']}")

                        if photo:

                            st.image(
                                photo,
                                width=220,
                            )

                        else:

                            st.info(
                                "No matching player photo was found."
                            )

                        st.caption(f"Player ID: {player_id}")

                        st.metric(
                            "Latest Recorded Market Value",
                            euro(player.get("market_value_eur")),
                        )

                        age = player.get("age")
                        position = player.get("position")
                        league = player.get("league")

                        info_col1, info_col2 = st.columns(2)

                        info_col1.metric(
                            "Age",
                            int(age) if pd.notna(age) else "N/A",
                        )

                        info_col2.write(
                            "**Position**"
                        )

                        info_col2.write(
                            str(position)
                            if pd.notna(position)
                            else "N/A"
                        )

                        st.write(
                            f"**League:** "
                            f"{league if pd.notna(league) else 'N/A'}"
                        )

                        st.caption(
                            f"Latest snapshot: "
                            f"{player['valuation_date']:%d %B %Y}"
                        )

            display_player_profile(
                profile_col1,
                player_one_latest,
                player_one_id,
                photo_one,
            )

            display_player_profile(
                profile_col2,
                player_two_latest,
                player_two_id,
                photo_two,
            )

            st.caption(
                "Photos are retrieved from matching Wikipedia article "
                "thumbnails when available. They are not supplied or "
                "verified by TransferIQ."
            )

            # ------------------------------------------------
            # E. MARKET VALUE AND MODEL ESTIMATE COMPARISON
            # ------------------------------------------------

            st.divider()
            st.subheader("Market Value Comparison")

            value_col1, value_col2, value_col3 = st.columns(3)

            value_col1.metric(
                name_one,
                euro(value_one),
            )

            value_col2.metric(
                name_two,
                euro(value_two),
            )

            if pd.notna(value_one) and pd.notna(value_two):

                difference = abs(value_one - value_two)

                if value_one > value_two:
                    higher_value_player = name_one
                elif value_two > value_one:
                    higher_value_player = name_two
                else:
                    higher_value_player = "Both players"

                value_col3.metric(
                    "Value Difference",
                    euro(difference),
                )

                if value_one == value_two:
                    st.info(
                        "Both players have the same latest recorded value."
                    )
                else:
                    st.caption(
                        f"**Higher recorded value:** {higher_value_player}"
                    )

            else:

                value_col3.metric("Value Difference", "N/A")

            # TransferIQ estimates are only available for
            # observations included in the held-out test period.
            st.markdown("#### TransferIQ Model Estimates")

            estimate_col1, estimate_col2 = st.columns(2)

            estimate_col1.metric(
                f"{name_one} — Model Estimate",
                euro(estimate_one),
            )

            estimate_col2.metric(
                f"{name_two} — Model Estimate",
                euro(estimate_two),
            )

            if pd.notna(estimate_one) and pd.notna(value_one):

                st.caption(
                    f"{name_one}: model estimate differs from the "
                    f"recorded value by "
                    f"{euro(estimate_one - value_one)}."
                )

            if pd.notna(estimate_two) and pd.notna(value_two):

                st.caption(
                    f"{name_two}: model estimate differs from the "
                    f"recorded value by "
                    f"{euro(estimate_two - value_two)}."
                )

            st.caption(
                "A missing estimate means the selected snapshot does not "
                "have a saved held-out test-period prediction."
            )

            # ------------------------------------------------
            # F. HEAD-TO-HEAD PERFORMANCE
            # ------------------------------------------------

            st.divider()
            st.subheader("90-Day Performance Head-to-Head")

            st.caption(
                "Statistics cover the 90 days before each player's "
                "respective latest historical valuation snapshot."
            )

            performance_fields = [
                ("appearances_90d", "Appearances"),
                ("goals_90d", "Goals"),
                ("assists_90d", "Assists"),
                ("minutes_90d", "Minutes played"),
            ]

            performance_rows = []
            chart_rows = []
            performance_wins = {name_one: 0, name_two: 0}

            for field, label in performance_fields:

                if field not in df.columns:
                    continue

                stat_one = pd.to_numeric(
                    player_one_latest.get(field),
                    errors="coerce",
                )

                stat_two = pd.to_numeric(
                    player_two_latest.get(field),
                    errors="coerce",
                )

                if pd.isna(stat_one) or pd.isna(stat_two):

                    leader = "Insufficient data"

                elif stat_one > stat_two:

                    leader = name_one
                    performance_wins[name_one] += 1

                elif stat_two > stat_one:

                    leader = name_two
                    performance_wins[name_two] += 1

                else:

                    leader = "Tie"

                performance_rows.append(
                    {
                        "Statistic": label,
                        name_one: (
                            f"{int(stat_one):,}"
                            if pd.notna(stat_one)
                            else "N/A"
                        ),
                        name_two: (
                            f"{int(stat_two):,}"
                            if pd.notna(stat_two)
                            else "N/A"
                        ),
                        "Higher figure": leader,
                    }
                )

                if (
                    pd.notna(stat_one)
                    and pd.notna(stat_two)
                ):

                    maximum = max(stat_one, stat_two)

                    if maximum > 0:

                        chart_rows.extend([
                            {
                                "Statistic": label,
                                "Player": name_one,
                                "Actual": stat_one,
                                "Relative value": stat_one / maximum * 100,
                            },
                            {
                                "Statistic": label,
                                "Player": name_two,
                                "Actual": stat_two,
                                "Relative value": stat_two / maximum * 100,
                            },
                        ])

            if performance_rows:

                st.dataframe(
                    pd.DataFrame(performance_rows),
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.info(
                    "No comparable performance statistics are available."
                )

            if chart_rows:

                st.markdown("#### Relative Performance Comparison")

                relative_chart = (
                    alt.Chart(pd.DataFrame(chart_rows))
                    .mark_bar()
                    .encode(
                        x=alt.X(
                            "Relative value:Q",
                            title="Relative value within each statistic (%)",
                            scale=alt.Scale(domain=[0, 110]),
                        ),
                        y=alt.Y(
                            "Statistic:N",
                            title=None,
                            sort=[
                                "Appearances",
                                "Goals",
                                "Assists",
                                "Minutes played",
                            ],
                        ),
                        color=alt.Color(
                            "Player:N",
                            title="Player",
                        ),
                        yOffset="Player:N",
                        tooltip=[
                            alt.Tooltip("Player:N"),
                            alt.Tooltip("Statistic:N"),
                            alt.Tooltip("Actual:Q", format=",.0f"),
                            alt.Tooltip(
                                "Relative value:Q",
                                format=".1f",
                            ),
                        ],
                    )
                    .properties(height=260)
                )

                st.altair_chart(
                    relative_chart,
                    use_container_width=True,
                )

                st.caption(
                    "Each statistic is scaled separately so appearances, "
                    "goals, assists and minutes can be compared visually. "
                    "The table above shows the actual figures."
                )

            # ------------------------------------------------
            # G. HISTORICAL MARKET VALUE TRAJECTORY
            # ------------------------------------------------

            st.divider()
            st.subheader("Historical Market Value Comparison")

            st.caption(
                "Follow how both players' recorded market values "
                "changed across their available historical snapshots."
            )

            value_one_history = (
                player_one_history[
                    ["valuation_date", "market_value_eur"]
                ]
                .copy()
                .assign(Player=label_one)
            )

            value_two_history = (
                player_two_history[
                    ["valuation_date", "market_value_eur"]
                ]
                .copy()
                .assign(Player=label_two)
            )

            value_comparison = pd.concat(
                [value_one_history, value_two_history],
                ignore_index=True,
            )

            value_comparison["market_value_eur"] = pd.to_numeric(
                value_comparison["market_value_eur"],
                errors="coerce",
            )

            value_comparison = (
                value_comparison
                .dropna(
                    subset=["valuation_date", "market_value_eur"]
                )
                .sort_values("valuation_date")
            )

            if not value_comparison.empty:

                comparison_chart = (
                    alt.Chart(value_comparison)
                    .mark_line(
                        point=alt.OverlayMarkDef(size=55),
                        strokeWidth=2.5,
                    )
                    .encode(
                        x=alt.X(
                            "valuation_date:T",
                            title="Valuation date",
                            axis=alt.Axis(
                                format="%b %Y",
                                tickCount=9,
                                labelAngle=-30,
                                grid=False,
                            ),
                        ),
                        y=alt.Y(
                            "market_value_eur:Q",
                            title="Recorded market value (€)",
                            scale=alt.Scale(zero=True),
                            axis=alt.Axis(format=",.0f"),
                        ),
                        color=alt.Color(
                            "Player:N",
                            title="Player",
                        ),
                        tooltip=[
                            alt.Tooltip("Player:N"),
                            alt.Tooltip(
                                "valuation_date:T",
                                title="Valuation date",
                                format="%d %B %Y",
                            ),
                            alt.Tooltip(
                                "market_value_eur:Q",
                                title="Recorded market value",
                                format=",.0f",
                            ),
                        ],
                    )
                    .properties(height=420)
                )

                st.altair_chart(
                    comparison_chart,
                    use_container_width=True,
                )

            else:

                st.info(
                    "There is not enough historical data to display "
                    "the market-value chart."
                )

            st.caption(
                "The two players may have different valuation dates. "
                "The chart displays actual recorded snapshots rather "
                "than interpolated values."
            )

            # ------------------------------------------------
            # H. AUTOMATIC COMPARISON SUMMARY
            # ------------------------------------------------

            st.divider()
            st.subheader("Comparison Summary")

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            if pd.notna(value_one) and pd.notna(value_two):

                if value_one > value_two:

                    summary_col1.metric(
                        "Higher Recorded Value",
                        name_one,
                    )

                elif value_two > value_one:

                    summary_col1.metric(
                        "Higher Recorded Value",
                        name_two,
                    )

                else:

                    summary_col1.metric(
                        "Recorded Value",
                        "Equal",
                    )

            else:

                summary_col1.metric(
                    "Recorded Value",
                    "Unavailable",
                )

            if performance_wins[name_one] > performance_wins[name_two]:

                performance_leader = name_one

            elif performance_wins[name_two] > performance_wins[name_one]:

                performance_leader = name_two

            else:

                performance_leader = "Tie"

            summary_col2.metric(
                "90-Day Categories Led",
                performance_leader,
            )

            summary_col3.metric(
                "Categories Won",
                f"{performance_wins[name_one]} - {performance_wins[name_two]}",
            )

            st.markdown("#### Key Findings")

            findings = []

            if pd.notna(value_one) and pd.notna(value_two):

                if value_one > value_two:

                    findings.append(
                        f"**{name_one}** has the higher recorded "
                        f"market value by **{euro(value_one - value_two)}**."
                    )

                elif value_two > value_one:

                    findings.append(
                        f"**{name_two}** has the higher recorded "
                        f"market value by **{euro(value_two - value_one)}**."
                    )

                else:

                    findings.append(
                        "Both players have the same recorded market value."
                    )

            if performance_leader != "Tie":

                findings.append(
                    f"**{performance_leader}** leads in more of the "
                    "available 90-day performance categories."
                )

            else:

                findings.append(
                    "Neither player leads in more 90-day performance categories."
                )

            if pd.notna(estimate_one) and pd.notna(estimate_two):

                if estimate_one > estimate_two:

                    findings.append(
                        f"TransferIQ estimated **{name_one}** at a "
                        f"higher value by **{euro(estimate_one - estimate_two)}**."
                    )

                elif estimate_two > estimate_one:

                    findings.append(
                        f"TransferIQ estimated **{name_two}** at a "
                        f"higher value by **{euro(estimate_two - estimate_one)}**."
                    )

                else:

                    findings.append(
                        "TransferIQ produced equal estimates for both players."
                    )

            for finding in findings:

                st.markdown(f"- {finding}")

            # ------------------------------------------------
            # I. FINAL INTERPRETATION
            # ------------------------------------------------

            st.info(
                "This comparison is a historical analytical tool. "
                "Market value, recent statistics and model estimates "
                "measure different things. They do not establish which "
                "player is better overall or predict future performance."
            )

            # ------------------------------------------------
            # J. DOWNLOAD COMPARISON DATA
            # ------------------------------------------------

            st.divider()

            st.subheader("Export Comparison")

            export_rows = []

            for player, player_id, player_label_text in [
                (player_one_latest, player_one_id, name_one),
                (player_two_latest, player_two_id, name_two),
            ]:

                export_rows.append({
                    "Player": player_label_text,
                    "Player ID": player_id,
                    "Snapshot Date": player["valuation_date"],
                    "League": player.get("league"),
                    "Position": player.get("position"),
                    "Age": player.get("age"),
                    "Recorded Market Value (€)": player.get(
                        "market_value_eur"
                    ),
                    "TransferIQ Estimate (€)": player.get(
                        "predicted_value_raw_eur"
                    ),
                    "Appearances (90d)": player.get("appearances_90d"),
                    "Goals (90d)": player.get("goals_90d"),
                    "Assists (90d)": player.get("assists_90d"),
                    "Minutes (90d)": player.get("minutes_90d"),
                })

            comparison_export = pd.DataFrame(export_rows)

            st.download_button(
                "Download Player Comparison (CSV)",
                data=comparison_export.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="transferiq_player_comparison.csv",
                mime="text/csv",
            )




# ============================================================
# 9. UNDERVALUED PLAYER DISCOVERY + SCOUTING SCORE
# ============================================================

elif page == "Undervalued Player Discovery":

    st.title("Undervalued Player Discovery")

    st.write(
        "Find historical test-period snapshots where TransferIQ's "
        "estimated market value is higher than the recorded market value."
    )

    st.info(
        "These are historical model signals, not confirmed bargains or "
        "current valuations. Results use only held-out Model A test "
        "predictions. Each player is represented by their latest "
        "available test-period snapshot."
    )

    required_columns = [
        "player_id",
        "player_name",
        "valuation_date",
        "market_value_eur",
        "predicted_value_raw_eur",
        "league",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        st.error(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    else:

        # ----------------------------------------------------
        # A. BUILD HISTORICAL CANDIDATE POOL
        # ----------------------------------------------------

        discovery = df.loc[
            df["predicted_value_raw_eur"].notna()
        ].copy()

        discovery = discovery.dropna(
            subset=[
                "player_id",
                "player_name",
                "valuation_date",
                "market_value_eur",
            ]
        )

        discovery["market_value_eur"] = pd.to_numeric(
            discovery["market_value_eur"], errors="coerce"
        )

        discovery["predicted_value_raw_eur"] = pd.to_numeric(
            discovery["predicted_value_raw_eur"], errors="coerce"
        )

        discovery = discovery.dropna(
            subset=[
                "market_value_eur",
                "predicted_value_raw_eur",
            ]
        )

        discovery = discovery.loc[
            discovery["market_value_eur"] > 0
        ].copy()

        discovery = (
            discovery.sort_values(["valuation_date", "competition_id"])
            .drop_duplicates(
                subset=["player_id"],
                keep="last",
            )
            .copy()
        )

        discovery["estimated_difference_eur"] = (
            discovery["predicted_value_raw_eur"]
            - discovery["market_value_eur"]
        )

        discovery["estimated_upside_pct"] = (
            discovery["estimated_difference_eur"]
            / discovery["market_value_eur"]
            * 100
        )

        discovery = discovery.loc[
            discovery["estimated_difference_eur"] > 0
        ].copy()

        if discovery.empty:

            st.warning(
                "No positive-upside players were found in the test data."
            )

        else:

            # ------------------------------------------------
            # B. DEFINE MARKET-VALUE SEGMENTS
            # ------------------------------------------------

            def market_value_segment(value):

                if value < 500_000:
                    return "Under €500K"

                if value < 1_000_000:
                    return "€500K–€1M"

                if value < 5_000_000:
                    return "€1M–€5M"

                if value < 20_000_000:
                    return "€5M–€20M"

                if value < 50_000_000:
                    return "€20M–€50M"

                return "Over €50M"

            discovery["Market value segment"] = (
                discovery["market_value_eur"]
                .apply(market_value_segment)
            )

            # ------------------------------------------------
            # C. HISTORICAL MODEL EVIDENCE
            # ------------------------------------------------

            value_segment_evidence = {}

            segment_rows = segments.loc[
                segments["Segment_Type"].eq("Market Value")
            ].copy()

            for segment_name in segment_rows["Segment"].dropna().unique():

                rows = segment_rows.loc[
                    segment_rows["Segment"].eq(segment_name)
                ]

                model_a_rows = rows.loc[
                    rows["Model"].astype(str).str.contains(
                        "Model A",
                        case=False,
                    )
                ]

                persistence_rows = rows.loc[
                    rows["Model"].astype(str).str.contains(
                        "Persistence",
                        case=False,
                    )
                ]

                if not model_a_rows.empty and not persistence_rows.empty:

                    model_a_mae = float(
                        model_a_rows.iloc[0]["MAE"]
                    )

                    persistence_mae = float(
                        persistence_rows.iloc[0]["MAE"]
                    )

                    if model_a_mae < persistence_mae:

                        value_segment_evidence[segment_name] = (
                            "Model A beat persistence baseline"
                        )

                    else:

                        value_segment_evidence[segment_name] = (
                            "Caution: persistence baseline performed better"
                        )

            discovery["Model evidence"] = (
                discovery["Market value segment"]
                .map(value_segment_evidence)
                .fillna("Insufficient segment evidence")
            )

            # ------------------------------------------------
            # D. CALCULATE SCOUTING SCORE
            # ------------------------------------------------
            #
            # Scores are calculated BEFORE interactive filters.
            # This prevents filters from changing player rankings.
            #
            # 30 points: upside percentile
            # 30 points: euro difference percentile
            # 20 points: age suitability
            # 20 points: historical model evidence
            # ------------------------------------------------

            discovery["Upside points"] = (
                discovery["estimated_upside_pct"]
                .rank(pct=True, method="average")
                * 30
            )

            discovery["Difference points"] = (
                discovery["estimated_difference_eur"]
                .rank(pct=True, method="average")
                * 30
            )

            discovery["age"] = pd.to_numeric(
                discovery["age"],
                errors="coerce",
            ) if "age" in discovery.columns else pd.NA

            # Age 22 receives the maximum score.
            # Each year away reduces the score by 12.5 points
            # before applying the 20% component weight.
            discovery["Age points"] = (
                (
                    100
                    - (discovery["age"] - 22).abs() * 12.5
                )
                .clip(lower=0, upper=100)
                .fillna(0)
                * 0.20
            )

            evidence_points = {
                "Model A beat persistence baseline": 20,
                "Insufficient segment evidence": 10,
                "Caution: persistence baseline performed better": 0,
            }

            discovery["Evidence points"] = (
                discovery["Model evidence"]
                .map(evidence_points)
                .fillna(10)
            )

            discovery["Scouting Score"] = (
                discovery["Upside points"]
                + discovery["Difference points"]
                + discovery["Age points"]
                + discovery["Evidence points"]
            ).clip(0, 100).round(1)

            # ------------------------------------------------
            # E. DATE FILTER
            # ------------------------------------------------

            st.caption(
                f"Snapshot coverage: "
                f"{discovery['valuation_date'].min():%d %b %Y} "
                f"to {discovery['valuation_date'].max():%d %b %Y}. "
                f"{len(discovery):,} players have positive estimated upside."
            )

            date_min = discovery["valuation_date"].min().date()
            date_max = discovery["valuation_date"].max().date()

            selected_date_range = st.date_input(
                "Snapshot date range",
                value=(date_min, date_max),
                min_value=date_min,
                max_value=date_max,
                key="discovery_snapshot_date_range",
            )

            if (
                isinstance(selected_date_range, (tuple, list))
                and len(selected_date_range) == 2
            ):
                date_start, date_end = selected_date_range
            else:
                date_start, date_end = date_min, date_max

            discovery = discovery.loc[
                discovery["valuation_date"].dt.date.between(
                    date_start,
                    date_end,
                )
            ].copy()

            if discovery.empty:

                st.warning(
                    "No player snapshots fall within the selected date range."
                )
                st.stop()

            # ------------------------------------------------
            # F. DISCOVERY FILTERS
            # ------------------------------------------------

            with st.expander("Discovery filters", expanded=True):

                filter_col1, filter_col2, filter_col3 = st.columns(3)

                league_options = sorted(
                    discovery["league"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                selected_leagues = filter_col1.multiselect(
                    "League",
                    options=league_options,
                    default=league_options,
                )

                if "position" in discovery.columns:

                    discovery["position"] = (
                        discovery["position"]
                        .fillna("Unknown")
                        .astype(str)
                    )

                else:

                    discovery["position"] = "Unknown"

                position_options = sorted(
                    discovery["position"].unique().tolist()
                )

                selected_positions = filter_col2.multiselect(
                    "Position",
                    options=position_options,
                    default=position_options,
                )

                valid_ages = discovery["age"].dropna()

                if not valid_ages.empty:

                    age_min = int(valid_ages.min())
                    age_max = int(valid_ages.max())

                    if age_min < age_max:

                        age_range = filter_col3.slider(
                            "Age range",
                            min_value=age_min,
                            max_value=age_max,
                            value=(age_min, age_max),
                        )

                    else:

                        age_range = (age_min, age_max)
                        filter_col3.caption(f"Age available: {age_min}")

                else:

                    age_range = None
                    filter_col3.caption("Age unavailable")

                value_col1, value_col2, value_col3 = st.columns(3)

                max_recorded_value = int(
                    max(1, discovery["market_value_eur"].max())
                )

                min_recorded_value = value_col1.slider(
                    "Minimum recorded value (€)",
                    min_value=0,
                    max_value=max_recorded_value,
                    value=min(500_000, max_recorded_value),
                    step=max(1, max_recorded_value // 1000),
                )

                max_upside = float(
                    discovery["estimated_upside_pct"].clip(
                        lower=0,
                        upper=500,
                    ).max()
                )

                max_upside = max(10.0, max_upside)

                minimum_upside = value_col2.slider(
                    "Minimum estimated upside (%)",
                    min_value=0.0,
                    max_value=max_upside,
                    value=min(10.0, max_upside),
                    step=1.0,
                )

                max_difference = float(
                    discovery["estimated_difference_eur"].max()
                )

                minimum_difference = value_col3.number_input(
                    "Minimum estimated difference (€)",
                    min_value=0.0,
                    max_value=max_difference,
                    value=0.0,
                    step=100_000.0,
                )

            filtered = discovery.loc[
                discovery["league"].astype(str).isin(selected_leagues)
                & discovery["position"].astype(str).isin(selected_positions)
                & (
                    discovery["market_value_eur"]
                    >= min_recorded_value
                )
                & (
                    discovery["estimated_upside_pct"]
                    >= minimum_upside
                )
                & (
                    discovery["estimated_difference_eur"]
                    >= minimum_difference
                )
            ].copy()

            if age_range is not None:

                filtered = filtered.loc[
                    filtered["age"].between(
                        age_range[0],
                        age_range[1],
                    )
                ].copy()

            # ------------------------------------------------
            # G. SORTING
            # ------------------------------------------------

            sort_choice = st.selectbox(
                "Rank results by",
                options=[
                    "Scouting Score",
                    "Estimated upside (%)",
                    "Estimated difference (€)",
                    "Model-estimated value (€)",
                ],
            )

            sort_columns = {
                "Scouting Score": "Scouting Score",
                "Estimated upside (%)": "estimated_upside_pct",
                "Estimated difference (€)": "estimated_difference_eur",
                "Model-estimated value (€)": "predicted_value_raw_eur",
            }

            filtered = filtered.sort_values(
                sort_columns[sort_choice],
                ascending=False,
            )

            # ------------------------------------------------
            # H. SUMMARY
            # ------------------------------------------------

            st.divider()
            st.subheader("Discovery Summary")

            summary_col1, summary_col2, summary_col3, summary_col4 = (
                st.columns(4)
            )

            summary_col1.metric(
                "Players matching filters",
                f"{len(filtered):,}",
            )

            if not filtered.empty:

                summary_col2.metric(
                    "Average estimated upside",
                    f"{filtered['estimated_upside_pct'].mean():.1f}%",
                )

                summary_col3.metric(
                    "Median estimated difference",
                    euro(
                        filtered["estimated_difference_eur"].median()
                    ),
                )

                summary_col4.metric(
                    "Average Scouting Score",
                    f"{filtered['Scouting Score'].mean():.1f}/100",
                )

            else:

                summary_col2.metric("Average estimated upside", "N/A")
                summary_col3.metric("Median estimated difference", "N/A")
                summary_col4.metric("Average Scouting Score", "N/A")

            # ------------------------------------------------
            # I. RESULTS
            # ------------------------------------------------

            if filtered.empty:

                st.warning(
                    "No players match these filters. Try lowering "
                    "the minimum value or upside threshold."
                )

            else:

                st.subheader("Scouting Shortlist")

                st.bar_chart(
                    filtered.head(15)
                    .set_index("player_name")["Scouting Score"]
                    .rename("Scouting Score (0–100)")
                )

                display = filtered.copy()

                display["Age"] = display["age"].apply(
                    lambda value: (
                        int(value) if pd.notna(value) else "N/A"
                    )
                )

                display["Recorded value"] = (
                    display["market_value_eur"].map(euro)
                )

                display["Model estimate"] = (
                    display["predicted_value_raw_eur"].map(euro)
                )

                display["Estimated difference"] = (
                    display["estimated_difference_eur"].map(euro)
                )

                display["Estimated upside"] = (
                    display["estimated_upside_pct"]
                    .map(lambda value: f"{value:.1f}%")
                )

                display["Scouting Score display"] = (
                    display["Scouting Score"]
                    .map(lambda value: f"{value:.1f}/100")
                )

                display["Score breakdown"] = display.apply(
                    lambda row: (
                        f"Upside {row['Upside points']:.1f}/30 | "
                        f"Difference {row['Difference points']:.1f}/30 | "
                        f"Age {row['Age points']:.1f}/20 | "
                        f"Evidence {row['Evidence points']:.1f}/20"
                    ),
                    axis=1,
                )

                display["Snapshot date"] = (
                    display["valuation_date"].dt.strftime("%d %b %Y")
                )

                display["Player"] = display["player_name"]
                display["League"] = display["league"]
                display["Position"] = display["position"]

                table_columns = [
                    "Player",
                    "League",
                    "Position",
                    "Age",
                    "Recorded value",
                    "Model estimate",
                    "Estimated difference",
                    "Estimated upside",
                    "Scouting Score display",
                    "Score breakdown",
                    "Model evidence",
                    "Snapshot date",
                ]

                st.dataframe(
                    display[table_columns].rename(
                        columns={
                            "Scouting Score display": "Scouting Score",
                            "Model evidence": "Model Evidence",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


                # --------------------------------------------
                # PLAYER SCOUTING PROFILE
                # --------------------------------------------

                st.divider()
                st.subheader("Player Scouting Profile")

                st.write(
                    "Select a player from the shortlist to inspect "
                    "their individual historical scouting profile."
                )

                profile_lookup = dict(
                    zip(
                        filtered["player_id"],
                        filtered["player_name"].astype(str),
                    )
                )

                selected_profile_id = st.selectbox(
                    "Select player for detailed analysis",
                    options=filtered["player_id"].tolist(),
                    format_func=lambda player_id: (
                        f"{profile_lookup[player_id]} "
                        f"(ID: {player_id})"
                    ),
                    key="scouting_profile_player",
                )

                selected_profile = filtered.loc[
                    filtered["player_id"] == selected_profile_id
                ].iloc[0]

                # Player's complete historical records
                player_history = (
                    df.loc[
                        df["player_id"] == selected_profile_id
                    ]
                    .sort_values("valuation_date")
                    .copy()
                )

                st.markdown(
                    f"### {selected_profile['player_name']}"
                )

                st.caption(
                    f"{selected_profile['league']} | "
                    f"{selected_profile['position']} | "
                    f"Snapshot: "
                    f"{selected_profile['valuation_date']:%d %B %Y}"
                )

                # Main scouting metrics
                profile_col1, profile_col2, profile_col3, profile_col4 = (
                    st.columns(4)
                )

                profile_col1.metric(
                    "Scouting Score",
                    f"{selected_profile['Scouting Score']:.1f}/100",
                )

                profile_col2.metric(
                    "Recorded Value",
                    euro(selected_profile["market_value_eur"]),
                )

                profile_col3.metric(
                    "TransferIQ Estimate",
                    euro(selected_profile["predicted_value_raw_eur"]),
                )

                profile_col4.metric(
                    "Estimated Upside",
                    f"{selected_profile['estimated_upside_pct']:.1f}%",
                )

                # Score breakdown
                st.markdown("#### Scouting Score Breakdown")

                score_breakdown = pd.DataFrame({
                    "Component": [
                        "Estimated upside",
                        "Estimated difference",
                        "Age suitability",
                        "Historical model evidence",
                    ],
                    "Points": [
                        selected_profile["Upside points"],
                        selected_profile["Difference points"],
                        selected_profile["Age points"],
                        selected_profile["Evidence points"],
                    ],
                    "Maximum": [30, 30, 20, 20],
                })

                score_breakdown["Points"] = (
                    score_breakdown["Points"].round(1)
                )

                st.dataframe(
                    score_breakdown,
                    use_container_width=True,
                    hide_index=True,
                )

                # Historical model reliability
                st.markdown("#### Model Reliability Assessment")

                model_evidence = selected_profile["Model evidence"]

                if model_evidence == "Model A beat persistence baseline":

                    st.success(
                        "Model A achieved a lower historical MAE than "
                        "the persistence baseline in this player's "
                        "market-value segment."
                    )

                elif "Caution" in model_evidence:

                    st.warning(
                        "The persistence baseline performed better "
                        "than Model A in this player's market-value "
                        "segment. Treat the estimate with extra caution."
                    )

                else:

                    st.info(
                        "There is insufficient segment-level evidence "
                        "to establish whether Model A outperformed "
                        "the persistence baseline."
                    )

                st.caption(
                    f"Market-value segment: "
                    f"{selected_profile['Market value segment']}"
                )

                # Historical valuation trajectory
                st.markdown("#### Historical Market Value Trajectory")

                if not player_history.empty:

                    history_chart = (
                        player_history[
                            [
                                "valuation_date",
                                "market_value_eur",
                                "predicted_value_raw_eur",
                            ]
                        ]
                        .dropna(subset=["valuation_date"])
                        .rename(
                            columns={
                                "market_value_eur": "Recorded value (€)",
                                "predicted_value_raw_eur": (
                                    "TransferIQ estimate (€)"
                                ),
                            }
                        )
                    )

                    # Use an explicit Altair scale so the value axis starts
                    # at zero and the two historical series are not distorted
                    # by Streamlit's automatic chart-domain inference.
                    import altair as alt

                    history_long = history_chart.melt(
                        id_vars=["valuation_date"],
                        value_vars=[
                            "Recorded value (€)",
                            "TransferIQ estimate (€)",
                        ],
                        var_name="Series",
                        value_name="Market value (€)",
                    ).dropna(subset=["Market value (€)"])

                    if not history_long.empty:
                        trajectory = (
                            alt.Chart(history_long)
                            .mark_line(point=alt.OverlayMarkDef(size=45))
                            .encode(
                                x=alt.X(
                                    "valuation_date:T",
                                    title="Valuation date",
                                    axis=alt.Axis(
                                        format="%b %Y",
                                        labelAngle=-35,
                                        tickCount=8,
                                        labelOverlap=True,
                                        labelFlush=True,
                                        grid=False,
                                    ),
                                ),
                                y=alt.Y(
                                    "Market value (€):Q",
                                    title="Market value (€)",
                                    scale=alt.Scale(domainMin=0, zero=True),
                                    axis=alt.Axis(format=",.0f"),
                                ),
                                color=alt.Color("Series:N", title="Series"),
                                tooltip=[
                                    alt.Tooltip("Series:N", title="Series"),
                                    alt.Tooltip(
                                        "valuation_date:T",
                                        title="Valuation date",
                                        format="%d %b %Y",
                                    ),
                                    alt.Tooltip(
                                        "Market value (€):Q",
                                        title="Market value",
                                        format=",.0f",
                                    ),
                                ],
                            )
                            .properties(height=360)
                        )
                        st.altair_chart(trajectory, use_container_width=True)
                    else:
                        st.info("No market-value points are available to chart.")

                    st.caption(
                        "Historical predictions appear only for snapshots "
                        "in the held-out test period."
                    )

                else:

                    st.info(
                        "No historical valuation records are available."
                    )

                # The selected shortlist row comes directly from the full
                # dataset, so its performance fields already belong to the
                # exact same player, valuation date, and competition. Using
                # this row avoids accidental fallback to a different snapshot.
                st.markdown("#### Latest 90-Day Performance")
                performance_snapshot = selected_profile

                performance_fields = [
                    ("appearances_90d", "Appearances"),
                    ("goals_90d", "Goals"),
                    ("assists_90d", "Assists"),
                    ("minutes_90d", "Minutes"),
                ]

                performance_columns = st.columns(4)

                for column, (field, label) in zip(
                    performance_columns,
                    performance_fields,
                ):
                    value = performance_snapshot.get(field)

                    if pd.isna(value):
                        display_value = "N/A"
                    else:
                        display_value = f"{int(value):,}"

                    column.metric(label, display_value)

                st.caption(
                    "Performance statistics cover the 90 days before "
                    "the selected historical valuation snapshot."
                )

                # Profile conclusion
                st.markdown("#### Scouting Assessment")

                st.write(
                    f"TransferIQ estimated this player's historical "
                    f"market value at "
                    f"**{euro(selected_profile['predicted_value_raw_eur'])}**, "
                    f"compared with a recorded value of "
                    f"**{euro(selected_profile['market_value_eur'])}**."
                )

                st.write(
                    f"The estimated difference was "
                    f"**{euro(selected_profile['estimated_difference_eur'])}**, "
                    f"with an estimated upside of "
                    f"**{selected_profile['estimated_upside_pct']:.1f}%**."
                )

                st.write(
                    "This is a historical model signal for further "
                    "scouting investigation, not proof that the player "
                    "was undervalued or would have been a successful signing."
                )


                # --------------------------------------------
                # J. CSV EXPORT
                # --------------------------------------------

                csv_columns = [
                    "player_id",
                    "player_name",
                    "league",
                    "position",
                    "age",
                    "valuation_date",
                    "market_value_eur",
                    "predicted_value_raw_eur",
                    "estimated_difference_eur",
                    "estimated_upside_pct",
                    "Scouting Score",
                    "Upside points",
                    "Difference points",
                    "Age points",
                    "Evidence points",
                    "Model evidence",
                ]

                export_data = filtered[
                    csv_columns
                ].copy()

                st.download_button(
                    "Download scouting shortlist (CSV)",
                    data=export_data.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="transferiq_scouting_score.csv",
                    mime="text/csv",
                )

                # --------------------------------------------
                # K. HIGH-VALUE CAUTION
                # --------------------------------------------

                high_value_count = int(
                    filtered["market_value_eur"]
                    .ge(50_000_000)
                    .sum()
                )

                if high_value_count:

                    st.warning(
                        f"{high_value_count:,} result(s) are in the €50M+ "
                        "segment. Historical evaluation showed that the "
                        "persistence baseline outperformed Model A here."
                    )

                # --------------------------------------------
                # L. SCORING METHODOLOGY
                # --------------------------------------------

                with st.expander("How the Scouting Score works"):

                    st.markdown(
                        """
                        The TransferIQ Scouting Score is a ranking
                        heuristic out of 100. It is not a probability
                        of future performance, transfer success, or
                        market-value growth.

                        | Component | Maximum |
                        |---|---:|
                        | Estimated upside percentile | 30 |
                        | Estimated difference percentile | 30 |
                        | Age suitability | 20 |
                        | Historical model evidence | 20 |
                        | **Total** | **100** |

                        **Age suitability:** Maximum points at age 22,
                        decreasing by 2.5 points for each year away.

                        **Historical evidence:** Model A outperforming
                        persistence receives 20 points. Insufficient
                        evidence receives 10. Persistence outperforming
                        Model A receives zero.

                        Scores are intended to prioritize further
                        scouting review, not make automated recruitment
                        decisions.
                        """
                    )

                st.caption(
                    "All results are historical. The score is a "
                    "transparent ranking heuristic, not a guarantee "
                    "or probability. Review player context before "
                    "drawing conclusions."
                )


# ============================================================
# 10. VALUATION ANALYSIS
# ============================================================

elif page == "Valuation Analysis":

    st.title("Valuation Analysis")

    st.write(
        "Compare TransferIQ predictions against actual "
        "historical market valuations."
    )

    st.caption(
        "This page uses the untouched test-period predictions."
    )

    chart_df = predictions[
        [
            "market_value_eur",
            "predicted_value_raw_eur"
        ]
    ].copy()

    chart_df = chart_df.rename(
        columns={
            "market_value_eur": "Actual Value",
            "predicted_value_raw_eur": "Predicted Value"
        }
    )

    chart_df["Actual Value"] = pd.to_numeric(
        chart_df["Actual Value"], errors="coerce"
    )
    chart_df["Predicted Value"] = pd.to_numeric(
        chart_df["Predicted Value"], errors="coerce"
    )
    chart_df = chart_df.dropna(
        subset=["Actual Value", "Predicted Value"]
    )

    st.subheader("Actual vs Predicted Values")

    if chart_df.empty:
        st.warning("No complete actual/predicted value pairs are available.")
    else:
        st.scatter_chart(
            chart_df,
            x="Actual Value",
            y="Predicted Value"
        )

    st.subheader("Prediction Error")

    error_df = predictions.copy()
    for column in ["market_value_eur", "predicted_value_raw_eur"]:
        error_df[column] = pd.to_numeric(
            error_df[column], errors="coerce"
        )
    error_df = error_df.dropna(
        subset=["market_value_eur", "predicted_value_raw_eur"]
    ).copy()

    error_df["Prediction Error"] = (
        error_df["predicted_value_raw_eur"]
        - error_df["market_value_eur"]
    )

    error_df["Absolute Error"] = (
        error_df["Prediction Error"].abs()
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Prediction Error",
        euro(error_df["Prediction Error"].mean())
    )

    col2.metric(
        "Median Absolute Error",
        euro(error_df["Absolute Error"].median())
    )

    st.subheader("Largest Prediction Errors")

    largest_errors = error_df.nlargest(
        20,
        "Absolute Error"
    )

    st.dataframe(
        largest_errors[
            [
                "player_name",
                "league",
                "market_value_eur",
                "predicted_value_raw_eur",
                "Prediction Error"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 11. LEAGUE ANALYSIS
# ============================================================

elif page == "League Analysis":

    st.title("League Analysis")

    st.write(
        "Compare TransferIQ's prediction performance "
        "across the five major European leagues."
    )

    league_data = segments[
        segments["Segment_Type"] == "League"
    ].copy()

    pivot = league_data.pivot(
        index="Segment",
        columns="Model",
        values="MAE"
    )

    st.subheader("MAE by League")

    # Use grouped bars so the two model errors are compared independently.
    import altair as alt

    league_chart_data = (
        pivot.reset_index()
        .melt(
            id_vars="Segment",
            var_name="Model",
            value_name="MAE",
        )
        .dropna(subset=["MAE"])
    )

    league_chart = (
        alt.Chart(league_chart_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "Segment:N",
                title="League",
                sort=list(pivot.index),
                axis=alt.Axis(labelAngle=-35),
            ),
            xOffset=alt.XOffset("Model:N"),
            y=alt.Y(
                "MAE:Q",
                title="Mean Absolute Error (€)",
                scale=alt.Scale(zero=True),
                axis=alt.Axis(format=",.0f"),
            ),
            color=alt.Color("Model:N", title="Model"),
            tooltip=[
                alt.Tooltip("Segment:N", title="League"),
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("MAE:Q", title="MAE", format=",.0f"),
            ],
        )
        .properties(height=320)
    )

    st.altair_chart(league_chart, use_container_width=True)

    st.subheader("Detailed League Metrics")

    display = league_data[
        [
            "Segment",
            "Model",
            "Rows",
            "MAE",
            "RMSE",
            "R2",
            "Bias",
            "WAPE_pct"
        ]
    ].copy()

    display = display.rename(
        columns={
            "Segment": "League",
            "R2": "R²",
            "WAPE_pct": "WAPE (%)"
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 12. MARKET SEGMENT ANALYSIS
# ============================================================

elif page == "Market Segments":

    st.title("Market Segment Analysis")

    st.write(
        "Examine how prediction performance changes "
        "at different player market-value levels."
    )

    segment_data = segments[
        segments["Segment_Type"] == "Market Value"
    ].copy()

    pivot = segment_data.pivot(
        index="Segment",
        columns="Model",
        values="MAE"
    )

    st.subheader("MAE by Market-Value Category")

    # Use grouped bars so the two model errors are compared independently.
    import altair as alt

    segment_chart_data = (
        pivot.reset_index()
        .melt(
            id_vars="Segment",
            var_name="Model",
            value_name="MAE",
        )
        .dropna(subset=["MAE"])
    )

    segment_chart = (
        alt.Chart(segment_chart_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "Segment:N",
                title="Market-value category",
                sort=list(pivot.index),
                axis=alt.Axis(labelAngle=-35),
            ),
            xOffset=alt.XOffset("Model:N"),
            y=alt.Y(
                "MAE:Q",
                title="Mean Absolute Error (€)",
                scale=alt.Scale(zero=True),
                axis=alt.Axis(format=",.0f"),
            ),
            color=alt.Color("Model:N", title="Model"),
            tooltip=[
                alt.Tooltip("Segment:N", title="Category"),
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("MAE:Q", title="MAE", format=",.0f"),
            ],
        )
        .properties(height=320)
    )

    st.altair_chart(segment_chart, use_container_width=True)

    st.subheader("Detailed Segment Metrics")

    display = segment_data[
        [
            "Segment",
            "Model",
            "Rows",
            "MAE",
            "RMSE",
            "R2",
            "Bias",
            "WAPE_pct"
        ]
    ].copy()

    display = display.rename(
        columns={
            "Segment": "Market Value Category",
            "R2": "R²",
            "WAPE_pct": "WAPE (%)"
        }
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "For players valued above €50M, the persistence "
        "baseline performs better than Model A. "
        "Treat predictions in this segment with extra caution."
    )


# ============================================================
# 13. FOOTER
# ============================================================


with st.container():
    st.divider()
    footer_left, footer_right = st.columns([3, 2])
    with footer_left:
        st.markdown(
            "**⚽ TransferIQ**  \
            <span style='color:#8FA497;font-size:0.78rem;'>Football market-value intelligence · V2 Model A</span>",
            unsafe_allow_html=True,
        )
    with footer_right:
        st.markdown(
            "<div style='text-align:right;color:#8FA497;font-size:0.76rem;'>"
            "Historical research only · Not live valuations or transfer fees</div>",
            unsafe_allow_html=True,
        )
