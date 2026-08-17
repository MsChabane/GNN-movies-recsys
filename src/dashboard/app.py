
import os
import sys
import json
import yaml
import requests
import streamlit as st

sys.path.insert(0, os.path.abspath("."))


st.set_page_config(
    page_title="LightGCN Recommender Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


API_BASE = os.environ.get("API_BASE", "http://localhost:8000")



@st.cache_data
def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


@st.cache_data
def load_metrics():
    path = "artifacts/metrics/metrics.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_test_summary():
    path = "artifacts/test_results/test_summary.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_stats():
    path = "artifacts/mappings/stats.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def check_api():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=2)
        return r.status_code == 200, r.json()
    except Exception:
        return False, None


def kv_row(label, value):
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(f"**{label}**")
    with col2:
        st.markdown(f"`{value}`")


st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg,#667eea 0%,#764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        color: #888;
        font-size: 1.0rem;
        margin-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        padding: 0 22px;
        background-color: #f0f2f6;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #667eea !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown('<div class="main-header">LightGCN Recommender</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Graph Neural Network based Movie Recommendation System</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown("### System Status")
    api_ok, api_info = check_api()
    if api_ok:
        st.success("API Server Online")
        st.caption(f"Device: `{api_info.get('device', '?')}`")
        st.caption(f"Users: `{api_info.get('num_users', '?')}`")
        st.caption(f"Items: `{api_info.get('num_items', '?')}`")
    else:
        st.error("API Server Offline")
        st.caption(f"Expected at: `{API_BASE}`")

    st.markdown("---")
    st.markdown("### About")
    st.info(
        "This dashboard visualizes the LightGCN recommendation "
        "system trained on the MovieLens dataset."
    )
    st.caption("Built with Streamlit, FastAPI, PyTorch Geometric")


tab1, tab2 = st.tabs(["Project Info", "Test Recommendations"])


with tab1:
    params = load_params()
    metrics = load_metrics()
    test_summary = load_test_summary()
    stats = load_stats()

    st.markdown("## Data Ingestion")
    with st.container(border=True):
        di = params["data_ingestion"]
        kv_row("Dataset URL", di["dataset_url"])
        kv_row("Raw Data Directory", di["raw_data_dir"])
        kv_row("Extracted Folder", di["extracted_folder"])

    st.markdown("## Preprocessing")
    with st.container(border=True):
        pp = params["preprocessing"]
        c1, c2 = st.columns(2)
        with c1:
            kv_row("Train File", pp["train_file"])
            kv_row("Test File", pp["test_file"])
            kv_row("Items File", pp["items_file"])
        with c2:
            kv_row("Rating Threshold", pp["rating_threshold"])
            kv_row("Preprocessed Dir", pp["preprocessed_dir"])
            kv_row("Mappings Dir", pp["mappings_dir"])

    if stats:
        st.markdown("## Dataset Statistics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Users", f"{stats['num_users']:,}")
        c2.metric("Movies", f"{stats['num_movies']:,}")
        c3.metric("Train Interactions", f"{stats['num_train_interactions']:,}")
        c4.metric("Test Interactions", f"{stats['num_test_interactions']:,}")

    st.markdown("## Model Configuration")
    with st.container(border=True):
        tr = params["training"]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Architecture**")
            kv_row("Model", "LightGCN")
            kv_row("Embedding Dim", tr["embedding_dim"])
            kv_row("Num Layers", tr["num_layers"])
        with c2:
            st.markdown("**Optimization**")
            kv_row("Loss", "BPR + L2 Reg")
            kv_row("Optimizer", "Adam")
            kv_row("Learning Rate", tr["learning_rate"])
            kv_row("Reg Weight", tr["reg_weight"])
        with c3:
            st.markdown("**Training**")
            kv_row("Epochs", tr["num_epochs"])
            kv_row("Batch Size", tr["batch_size"])
            kv_row("Eval Every", f"{tr['eval_every']} epochs")
            kv_row("Patience", tr["patience"])
            kv_row("Seed", tr["seed"])

    st.markdown("## Training Results")
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Recall@10", f"{metrics.get('best_recall@10', 0):.4f}")
        c2.metric("Best Epoch", metrics.get("best_epoch", "-"))
        c3.metric("Recall@10", f"{metrics.get('Recall@10', 0):.4f}")
        c4.metric("NDCG@10", f"{metrics.get('NDCG@10', 0):.4f}")

        with st.expander("Final Metrics at All K"):
            cols = st.columns(4)
            for i, k in enumerate([5, 10, 20, 50]):
                with cols[i]:
                    st.markdown(f"**K = {k}**")
                    kv_row("Recall", f"{metrics.get(f'Recall@{k}', 0):.4f}")
                    kv_row("Precision", f"{metrics.get(f'Precision@{k}', 0):.4f}")
                    kv_row("NDCG", f"{metrics.get(f'NDCG@{k}', 0):.4f}")
    else:
        st.warning("Training metrics not found. Run `dvc repro training`.")

    training_plot = "artifacts/plots/training_curves.png"
    if os.path.exists(training_plot):
        st.markdown("### Training Curves")
        st.image(training_plot, use_container_width=True)

    st.markdown("## Test Results")
    if test_summary:
        pk = test_summary["primary_top_k"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Hit Rate @ {pk}", f"{test_summary['overall_hit_rate']:.4f}")
        c2.metric("Users with Hits",
                  f"{test_summary['users_with_at_least_one_hit']}",
                  f"{test_summary['percent_users_with_hit']:.2f}%")
        c3.metric("Total Hits", f"{test_summary['total_hits']:,}")
        c4.metric("Avg Hits per User", f"{test_summary['avg_hits_per_user']:.2f}")

        with st.expander("Metrics at different K values"):
            mpk = test_summary["metrics_per_k"]
            cols = st.columns(len(mpk))
            for i, (k, m) in enumerate(sorted(mpk.items(), key=lambda x: int(x[0]))):
                with cols[i]:
                    st.markdown(f"**K = {k}**")
                    kv_row("Recall", f"{m['recall']:.4f}")
                    kv_row("Precision", f"{m['precision']:.4f}")
                    kv_row("NDCG", f"{m['ndcg']:.4f}")

        st.markdown("### Test Plots")
        plots = [
            ("artifacts/plots/hit_rate_distribution.png", "Hit Rate Distribution"),
            ("artifacts/plots/hits_per_user.png", "Number of Hits per User"),
            ("artifacts/plots/metrics_at_k.png", "Metrics at Different K"),
        ]
        for path, title in plots:
            if os.path.exists(path):
                st.markdown(f"**{title}**")
                st.image(path, use_container_width=True)
    else:
        st.warning("Test results not found. Run `dvc repro testing`.")


with tab2:
    st.markdown("## Recommendation Testing Interface")
    st.markdown("Test the deployed model through the FastAPI service.")

    if not api_ok:
        st.error("API is not reachable. Start the FastAPI server first.")
        st.code(f"Expected: {API_BASE}", language="bash")
        st.stop()

    max_user = api_info.get("num_users", 943)

    st.markdown("### Single User Recommendation")
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            user_id = st.number_input(
                "User ID", min_value=1, max_value=max_user, value=1, step=1
            )
        with c2:
            top_k = st.slider("Top K", 1, 50, 10)
        with c3:
            exclude_seen = st.checkbox("Exclude Seen", value=True)

        if st.button("Get Recommendations", type="primary", use_container_width=True):
            with st.spinner("Fetching recommendations..."):
                try:
                    r = requests.get(
                        f"{API_BASE}/recommend/{user_id}",
                        params={"top_k": top_k, "exclude_seen": exclude_seen},
                        timeout=10,
                    ).json()

                    if r.get("error"):
                        st.error(r["error"])
                    else:
                        st.success(f"Found {len(r['recommendations'])} recommendations")

                        for item in r["recommendations"]:
                            with st.container(border=True):
                                cc1, cc2, cc3 = st.columns([1, 6, 2])
                                with cc1:
                                    st.markdown(f"### #{item['rank']}")
                                with cc2:
                                    st.markdown(f"**{item['title']}**")
                                    st.caption(f"Movie ID: {item['movie_id']}")
                                with cc3:
                                    st.metric("Score", f"{item['score']:.4f}")
                except Exception as e:
                    st.error(f"Request failed: {e}")

    st.markdown("### User Profile (Seen Movies)")
    with st.container(border=True):
        c1, c2 = st.columns([2, 1])
        with c1:
            profile_user = st.number_input(
                "User ID for profile", min_value=1, max_value=max_user, value=1,
                step=1, key="profile_uid"
            )
        with c2:
            profile_limit = st.slider("Show up to", 5, 50, 15, key="profile_limit")

        if st.button("Show Profile", use_container_width=True):
            with st.spinner("Loading profile..."):
                try:
                    r = requests.get(
                        f"{API_BASE}/user/{profile_user}",
                        params={"limit": profile_limit},
                        timeout=10,
                    ).json()

                    if not r.get("exists"):
                        st.error(f"User {profile_user} not found")
                    else:
                        st.info(f"User has **{r['num_seen_items']}** seen movies in training data.")
                        for m in r["seen_movies"]:
                            st.markdown(f"- {m['title']}  \n  <sub>ID: `{m['movie_id']}`</sub>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Request failed: {e}")

    st.markdown("### Batch Recommendations")
    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 1, 1])
        with c1:
            batch_input = st.text_input(
                "User IDs (comma separated)", value="1, 5, 10, 50, 100"
            )
        with c2:
            batch_k = st.slider("Top K", 1, 20, 5, key="batch_k")
        with c3:
            batch_exclude = st.checkbox("Exclude Seen", value=True, key="batch_exclude")

        if st.button("Run Batch", use_container_width=True):
            try:
                user_ids = [int(x.strip()) for x in batch_input.split(",") if x.strip()]
            except ValueError:
                st.error("Invalid user IDs. Use comma-separated integers.")
                user_ids = []

            if user_ids:
                with st.spinner(f"Fetching for {len(user_ids)} users..."):
                    try:
                        r = requests.post(
                            f"{API_BASE}/recommend/batch",
                            json={
                                "user_ids": user_ids,
                                "top_k": batch_k,
                                "exclude_seen": batch_exclude,
                            },
                            timeout=15,
                        ).json()

                        for result in r["results"]:
                            with st.expander(f"User {result['user_id']} - {len(result['recommendations'])} recommendations"):
                                if result.get("error"):
                                    st.error(result["error"])
                                else:
                                    for item in result["recommendations"]:
                                        st.markdown(
                                            f"**#{item['rank']}** {item['title']} "
                                            f"- score: `{item['score']:.4f}`"
                                        )
                    except Exception as e:
                        st.error(f"Request failed: {e}")
