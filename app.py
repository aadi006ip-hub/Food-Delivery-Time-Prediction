"""Delivery ETA dashboard — run with: streamlit run app.py."""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from prediction import (
    ROOT, MODEL_PATH, EXAMPLE, FEATURES, TRAFFIC, CATEGORIES, haversine, load_model, predict,
)

st.set_page_config(page_title="Delivery ETA | Food Delivery Predictor", page_icon="🚴", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {background: #e8f0eb;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color: #34574c;}
[data-testid="stMetric"] {background: white; border: 1px solid #dce5df; border-radius: 12px; padding: 18px;}
[data-testid="stMetricValue"] {font-weight: 650;}
[data-testid="stForm"] {background: #fff; padding: 1.4rem; border: 1px solid #dce5df; border-radius: 16px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color: #dce5df !important;}
.eta-card {background: linear-gradient(135deg,#0d5f4c,#0c8869);color:white;
padding: 25px 26px; border-radius: 17px; margin: 0 0 15px 0;}
.eta-card p {margin:0;color:#d0f4e3;font-size:14px;}
.eta-card h2 {margin:8px 0;font-size:54px;line-height:1.02;color:white;}
.eta-card small {font-size:15px;color:#d0f4e3;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def model_bundle():
    return load_model()


try:
    bundle = model_bundle()
except (FileNotFoundError, ValueError, ImportError) as exc:
    st.error("Model unavailable. Generate the deployment artifact with `python train_model.py` and restart the app.")
    st.caption(str(exc))
    st.stop()

meta = bundle["metadata"]
with st.sidebar:
    st.title("Delivery ETA")
    st.caption("Machine learning · Food logistics")
    page = st.radio("Navigation", ["Predict ETA", "Batch predictions", "Model insights"], label_visibility="collapsed")
    st.divider()
    st.caption("INFERENCE MODEL")
    st.write("**Tuned XGBoost**")
    st.metric("Test RMSE", f"{meta['rmse']:.2f} min")
    st.caption("Model trained on historical orders. Predictions are estimates, not live navigation ETAs.")
    st.link_button("View source repository", "https://github.com/aadi006ip-hub/Food-Delivery-Time-Prediction", width="stretch")


def category(column, label, default=None, display=None):
    choices = CATEGORIES[column]
    return st.selectbox(label, choices, index=choices.index(default or EXAMPLE[column]),
                        format_func=display or str)


def predict_page():
    st.title("Food delivery time prediction")
    st.write("Estimate the time an order will take using delivery distance, rider details and operating conditions.")
    left, right = st.columns([1.13, 1], gap="large")
    with left:
        st.subheader("Order details")
        mode = st.radio("Distance input", ["Enter distance", "Calculate from coordinates"], horizontal=True)
        with st.form("order"):
            if mode == "Enter distance":
                distance = st.number_input("Straight-line delivery distance (km)", min_value=0., max_value=99.99, value=5., step=.1)
            else:
                st.caption("Enter restaurant and customer coordinates in decimal degrees.")
                a, b = st.columns(2)
                with a:
                    lat1 = st.number_input("Restaurant latitude", -90., 90., 22.745049, format="%.6f")
                    lon1 = st.number_input("Restaurant longitude", -180., 180., 75.892471, format="%.6f")
                with b:
                    lat2 = st.number_input("Customer latitude", -90., 90., 22.765049, format="%.6f")
                    lon2 = st.number_input("Customer longitude", -180., 180., 75.912471, format="%.6f")
                distance = float(haversine(lat1, lon1, lat2, lon2))
            a, b = st.columns(2)
            with a:
                hour = st.slider("Order hour (24-hour clock)", 0, 23, 19, format="%d:00")
                order = category("Type_of_order", "Order type")
                weather = category("Weatherconditions", "Weather")
            with b:
                traffic = st.selectbox("Road traffic", list(TRAFFIC), index=1)
                city = category("City", "City type", display=lambda x: "Metropolitan" if x == "Metropolitian" else x)
                festival = category("Festival", "Festival day")
            st.markdown("#### Delivery partner")
            a, b = st.columns(2)
            with a:
                age = st.number_input("Rider age", 15, 50, 28)
                rating = st.slider("Rider rating", 1.0, 5.0, 4.7, step=.1)
            with b:
                vehicle = category("Type_of_vehicle", "Vehicle type", display=lambda x: x.replace("_", " ").title())
                condition = st.selectbox("Vehicle condition", [0, 1, 2, 3], index=2, help="Original dataset's condition score, 0–3.")
            multiple = st.slider("Multiple deliveries (dataset count)", 0, 3, 1)
            submitted = st.form_submit_button("Predict delivery time", type="primary", width="stretch")
        if submitted:
            order_data = {
                "Delivery_person_Age": age, "Delivery_person_Ratings": rating, "distance_km": distance,
                "order_hour": hour, "Road_traffic_density": traffic, "Vehicle_condition": condition,
                "multiple_deliveries": multiple, "Type_of_order": order, "Type_of_vehicle": vehicle,
                "Festival": festival, "City": city, "Weatherconditions": weather,
            }
            try:
                eta = float(predict(pd.DataFrame([order_data]), bundle)[0])
                st.session_state["estimate"] = (order_data, eta)
            except ValueError as exc:
                st.error(str(exc))
                st.session_state.pop("estimate", None)
    with right:
        st.subheader("Delivery estimate")
        example = "estimate" not in st.session_state
        if example:
            row = EXAMPLE.copy()
            eta = float(predict(pd.DataFrame([row]), bundle)[0])
        else:
            row, eta = st.session_state["estimate"]
        st.markdown(f"""
        <div class="eta-card"><p>{'EXAMPLE ESTIMATE' if example else 'PREDICTED DELIVERY TIME'}</p>
        <h2>{eta:.1f} <span style="font-size:26px">min</span></h2>
        <small>{row['distance_km']:.2f} km · {row['Road_traffic_density']} traffic · {row['Weatherconditions']} weather</small>
        </div>""", unsafe_allow_html=True)
        if example:
            st.caption("Preview using the default order. Submit the form to get your own estimate.")
        else:
            st.caption("Based on the last submitted order.")
        c1, c2 = st.columns(2)
        c1.metric("Typical absolute error", f"{meta['mae']:.1f} min", help="Mean absolute error on held-out historical orders.")
        c2.metric("Delivery distance", f"{row['distance_km']:.2f} km")
        if row["distance_km"] > meta["distance_p95"]:
            st.warning("Distance is above the 95th percentile of training trips; interpret this estimate cautiously.")
        st.markdown("#### What if traffic changes?")
        scenarios = pd.DataFrame([{**row, "Road_traffic_density": level} for level in TRAFFIC])
        scenarios["ETA (min)"] = np.round(predict(scenarios, bundle), 1)
        fig = go.Figure(go.Bar(
            x=list(TRAFFIC), y=scenarios["ETA (min)"],
            marker_color=["#0c765e" if t == row["Road_traffic_density"] else "#bdcec5" for t in TRAFFIC],
            text=[f"{v:.1f} min" for v in scenarios["ETA (min)"]], textposition="outside",
        ))
        fig.update_layout(height=280, margin=dict(l=8, r=8, t=25, b=8),
                          yaxis_title="Estimated minutes", yaxis_range=[0, scenarios["ETA (min)"].max()*1.20],
                          xaxis_title="", plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Each bar changes only traffic density. These are model scenarios, not causal forecasts.")
        with st.expander("How the estimate is calculated"):
            st.write("The app encodes the 12 order features into the original 21 model inputs, applies the fitted StandardScaler, and passes them to the tuned XGBoost regressor. Coordinate mode uses Haversine distance, not road-network distance.")


def batch_page():
    st.title("Batch delivery predictions")
    st.write("Estimate multiple orders at once. Upload a CSV using the template below and download the results.")
    template = pd.DataFrame([EXAMPLE, {**EXAMPLE, "Road_traffic_density": "Jam", "distance_km": 10.0}])[FEATURES]
    st.download_button("Download CSV template", template.to_csv(index=False), "delivery_orders_template.csv",
                       mime="text/csv", type="secondary")
    with st.expander("Accepted columns and values"):
        st.dataframe(pd.DataFrame({"Column": FEATURES, "Example": [str(EXAMPLE[col]) for col in FEATURES]}),
                     hide_index=True, width="stretch")
        st.caption("Use decimal distances below 100 km, integer hours 0–23, ages 15–50, rating 1–5, and counts 0–3.")
        for col, values in {"Road_traffic_density": list(TRAFFIC), **CATEGORIES}.items():
            st.write(f"**{col}:** {', '.join(values)}")
    up = st.file_uploader("Upload order CSV", type=["csv"], help="Maximum 10,000 rows.")
    if up is not None:
        try:
            frame = pd.read_csv(up)
            if len(frame) > 10_000:
                raise ValueError("Please upload at most 10,000 rows.")
            result = frame.copy()
            result["Predicted_delivery_minutes"] = np.round(predict(frame, bundle), 2)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            st.error(f"Cannot process CSV: {exc}")
            return
        a, b, c = st.columns(3)
        a.metric("Orders predicted", f"{len(result):,}")
        b.metric("Mean ETA", f"{result.Predicted_delivery_minutes.mean():.1f} min")
        c.metric("Longest ETA", f"{result.Predicted_delivery_minutes.max():.1f} min")
        st.dataframe(result, hide_index=True, width="stretch")
        st.download_button("Download predictions", result.to_csv(index=False), "delivery_predictions.csv",
                           mime="text/csv", type="primary")


def insights_page():
    st.title("Model insights")
    st.write("Held-out evaluation of the regenerated deployment model and comparison with the original notebook.")
    a, b, c, d = st.columns(4)
    a.metric("Test R²", f"{meta['r2']:.3f}")
    b.metric("Test RMSE", f"{meta['rmse']:.2f} min")
    c.metric("Mean absolute error", f"{meta['mae']:.2f} min")
    d.metric("Test orders", f"{meta['test_rows']:,}")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Actual vs. predicted")
        sample = pd.read_csv(ROOT / "artifacts" / "holdout_sample.csv")
        scatter = px.scatter(sample, x="Actual (min)", y="Predicted (min)", opacity=.6,
                             color_discrete_sequence=["#0c765e"])
        low, high = sample.min().min(), sample.max().max()
        scatter.add_shape(type="line", x0=low, y0=low, x1=high, y1=high,
                          line=dict(color="#75847c", dash="dash"))
        scatter.update_layout(height=360, margin=dict(l=8,r=8,t=10,b=8))
        st.plotly_chart(scatter, width="stretch", config={"displayModeBar": False})
        st.caption("600 sampled test orders; dashed line represents perfect predictions.")
    with b:
        st.subheader("Most important features")
        importances = pd.DataFrame({"Feature": bundle["feature_names"], "Importance": bundle["model"].feature_importances_})
        importances = importances.sort_values("Importance", ascending=False).head(10).sort_values("Importance")
        importances["Feature"] = importances["Feature"].str.replace("_", " ")
        chart = px.bar(importances, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#0c765e"])
        chart.update_layout(height=360, margin=dict(l=8,r=8,t=10,b=8), yaxis_title=None, xaxis_title="Relative model importance")
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
        st.caption("XGBoost feature importance indicates model usage, not causation.")
    st.subheader("Original notebook comparison")
    models = pd.DataFrame({"Model": ["Linear Regression", "Decision Tree", "Random Forest", "XGBoost (tuned)"],
                           "Test RMSE (min)": [6.21, 5.46, 4.03, 3.91],
                           "Test R²": [.57, .67, .82, .83]})
    st.dataframe(models, hide_index=True, width="stretch")
    st.caption("These are the saved notebook results. The deployment artifact was retrained from the repository data with the same tuned settings; missing-value imputation is now fitted on training data only.")
    with st.expander("Training details"):
        st.write(f"Used {meta['orders']:,} cleaned orders, an 80/20 split (random state 42), and 21 encoded features.")
        st.json(meta["parameters"])
    st.info("The model estimates historical delivery durations; it has no live weather, traffic, routing or courier availability feed.")


if page == "Predict ETA":
    predict_page()
elif page == "Batch predictions":
    batch_page()
else:
    insights_page()
