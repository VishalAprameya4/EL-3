"""Streamlit replay for the frozen GSM8K pilot outputs."""

import csv
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation_metrics import score_routes  # noqa: E402

PREDICTIONS_PATH = ROOT / "results" / "demo_predictions.json"
COST_QUALITY_PATH = ROOT / "results" / "cost_quality.csv"
TARGETS = {"25%": 0.25, "50%": 0.50, "75%": 0.75}
ROUTERS = {
    "Learned classifier": "learned",
    "Random baseline": "random",
    "Always weak": "always weak",
    "Always strong": "always strong",
}
WEAK_MODEL = "Qwen2.5-1.5B-Instruct"
STRONG_MODEL = "Qwen2.5-7B-Instruct"


@st.cache_data
def load_predictions():
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            "Replay records are missing. Run the documented materialization command first."
        )
    return json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_result_rows():
    with COST_QUALITY_PATH.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def route_vector(items, router, target_share, seed):
    key = f"{target_share:.2f}"
    if router == "always weak":
        return [False] * len(items)
    if router == "always strong":
        return [True] * len(items)
    if router == "learned":
        return [bool(item["decisions"]["learned"][key]) for item in items]
    return [bool(item["decisions"]["random"][key][str(seed)]) for item in items]


def get_reference_row(rows, router, target_share, seed):
    target = f"{target_share:.2f}"
    for row in rows:
        if row["router"] != router or float(row["target_share"]) != target_share:
            continue
        if router == "random" and row["seed"] != str(seed):
            continue
        if router != "random" and row["seed"] != "NA":
            continue
        return row
    return None


st.set_page_config(page_title="Router Replay Demo", page_icon="↗", layout="wide")
st.title("RouteLLM-Style Router Prototype")
st.caption("GSM8K pilot · Route decisions and answer outputs from the frozen evaluation")
st.warning("Replay of precomputed outputs. No models run in this app.", icon="ℹ️")
st.markdown(
    "RouteLLM (lm-sys) provides the routing framework. This replay demonstrates the "
    "project's correctness-trained router and its baselines on the saved pilot items."
)

try:
    replay = load_predictions()
    csv_rows = load_result_rows()
except (FileNotFoundError, json.JSONDecodeError) as exc:
    st.error(str(exc))
    st.stop()

items = replay["items"]
if not items:
    st.error("The saved replay contains no test items.")
    st.stop()

left, center, right = st.columns([1.2, 1, 1.4])
with left:
    router_label = st.selectbox("Router", list(ROUTERS))
with center:
    target_label = st.radio("Target strong-call share", list(TARGETS), horizontal=True)
with right:
    item_index = st.slider("Pilot test item", min_value=1, max_value=len(items), value=1) - 1

router = ROUTERS[router_label]
target_share = TARGETS[target_label]
seed = 0
if router == "random":
    seed = st.selectbox("Random seed", replay["random_seeds"])

item = items[item_index]
routes = route_vector(items, router, target_share, seed)
strong_routed = routes[item_index]
selected_model = STRONG_MODEL if strong_routed else WEAK_MODEL
selected_answer = item["strong_answer"] if strong_routed else item["weak_answer"]
selected_correct = item["strong_correct"] if strong_routed else item["weak_correct"]

st.subheader(f"Question {item_index + 1} of {len(items)}")
st.markdown(item["question"])

route_col, answer_col = st.columns(2)
with route_col:
    st.markdown("#### Route decision")
    st.metric("Selected destination", "Strong model" if strong_routed else "Weak model")
    st.caption(selected_model)
with answer_col:
    st.markdown("#### Precomputed answer")
    st.write(selected_answer if selected_answer is not None else "No parsed answer was saved.")
    st.caption("Correct" if selected_correct else "Incorrect")

with st.expander("Compare saved model outputs and gold answer"):
    st.write(f"**Gold answer:** {item['gold_answer']}")
    weak_col, strong_col = st.columns(2)
    with weak_col:
        st.markdown(f"**{WEAK_MODEL}**")
        st.write(item["weak_answer"])
        st.caption("Correct" if item["weak_correct"] else "Incorrect")
    with strong_col:
        st.markdown(f"**{STRONG_MODEL}**")
        st.write(item["strong_answer"])
        st.caption("Correct" if item["strong_correct"] else "Incorrect")

summary = score_routes(
    router=router,
    target_share=target_share,
    route_strong=routes,
    weak=[row["weak_correct"] for row in items],
    strong=[row["strong_correct"] for row in items],
    n_test=len(items),
    seed=seed if router == "random" else "NA",
)
reference = get_reference_row(csv_rows, router, target_share, seed)

st.divider()
st.subheader("Summary for this router and target")
metric_a, metric_b, metric_c = st.columns(3)
metric_a.metric("Actual strong-call share", f"{summary['realized_strong_share']:.1%}")
metric_b.metric("Accuracy", f"{summary['accuracy']:.1%}")
metric_c.metric("Test items", summary["n_test"])

if reference:
    share_match = abs(summary["realized_strong_share"] - float(reference["realized_strong_share"])) < 1e-12
    accuracy_match = abs(summary["accuracy"] - float(reference["accuracy"])) < 1e-12
    if share_match and accuracy_match:
        st.success(
            "Matches `results/cost_quality.csv`: "
            f"share {float(reference['realized_strong_share']):.1%}, "
            f"accuracy {float(reference['accuracy']):.1%}."
        )
    else:
        st.error("The replay summary does not match `results/cost_quality.csv`.")
else:
    st.info("No aggregate CSV row applies to this router and target selection.")

st.caption(
    "This app replays the 200 saved GSM8K test items. It accepts no new prompts and runs no "
    "answer models or external APIs."
)
