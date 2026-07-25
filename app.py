import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/kmeans_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("📌 Dashboard Menu")

page = st.sidebar.radio(
    "Select",
    [
        "Dashboard",
        "Predict Customer",
        "Upload CSV"
    ]
)

# -----------------------------
# Dashboard
# -----------------------------
if page == "Dashboard":

    st.title("📊 Customer Segmentation Dashboard")

    df = pd.read_csv("data/Mall_Customers.csv")

    # Create customer clusters
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
    scaled = scaler.transform(X)
    df["Cluster"] = model.predict(scaled)

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("👥 Total Customers", len(df))
    col2.metric("🎂 Average Age", round(df["Age"].mean(), 1))
    col3.metric(
        "💰 Avg Income",
        f'{round(df["Annual Income (k$)"].mean(),1)} k$'
    )
    col4.metric(
        "🛒 Avg Spending",
        round(df["Spending Score (1-100)"].mean(),1)
    )

    st.divider()

    st.subheader("📋 Dataset Preview")
    st.dataframe(df)

    st.divider()

    st.subheader("📈 Customer Segments")

    fig, ax = plt.subplots(figsize=(9,6))

    for cluster in sorted(df["Cluster"].unique()):

        cluster_data = df[df["Cluster"] == cluster]

        ax.scatter(
            cluster_data["Annual Income (k$)"],
            cluster_data["Spending Score (1-100)"],
            s=70,
            label=f"Cluster {cluster}"
        )

    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score")
    ax.set_title("Customer Segmentation")
    ax.legend()

    st.pyplot(fig)

    st.subheader("📊 Cluster Distribution")

    cluster_counts = df["Cluster"].value_counts().sort_index()

    fig2, ax2 = plt.subplots(figsize=(8,4))

    ax2.bar(
        cluster_counts.index.astype(str),
        cluster_counts.values
    )

    ax2.set_xlabel("Cluster")
    ax2.set_ylabel("Number of Customers")

    st.pyplot(fig2)
    # -----------------------------
# Prediction Page
# -----------------------------
elif page == "Predict Customer":

    st.title("🎯 Predict Customer Segment")

    st.write("Enter the customer details below to predict the customer segment.")

    age = st.slider(
        "Age",
        min_value=18,
        max_value=70,
        value=30
    )

    income = st.slider(
        "Annual Income (k$)",
        min_value=10,
        max_value=150,
        value=60
    )

    score = st.slider(
        "Spending Score (1-100)",
        min_value=1,
        max_value=100,
        value=50
    )

    if st.button("Predict Customer"):

        input_data = np.array([[income, score]])

        input_scaled = scaler.transform(input_data)

        cluster = model.predict(input_scaled)[0]

        segments = {

            0: {
                "name": "Balanced Customer",
                "description": "Moderate income with average spending habits.",
                "recommendation": "Offer loyalty rewards and personalized discounts."
            },

            1: {
                "name": "Premium Customer",
                "description": "High income customers with high spending behavior.",
                "recommendation": "Recommend luxury products, VIP memberships and exclusive offers."
            },

            2: {
                "name": "High Spending Customer",
                "description": "Customers who spend heavily regardless of income.",
                "recommendation": "Promote premium shopping experiences and limited-time offers."
            },

            3: {
                "name": "Careful Customer",
                "description": "High income customers who spend carefully.",
                "recommendation": "Encourage purchases with personalized recommendations and coupons."
            },

            4: {
                "name": "Budget Customer",
                "description": "Low income customers with lower spending.",
                "recommendation": "Focus on affordable products and value-for-money deals."
            }

        }

        customer = segments[cluster]

        st.success("Prediction Completed Successfully!")

        st.metric(
            label="Predicted Cluster",
            value=f"Cluster {cluster}"
        )

        st.markdown(f"## 🎯 {customer['name']}")

        st.write("### 📌 Customer Description")
        st.info(customer["description"])

        st.write("### 💡 Recommended Marketing Strategy")
        st.success(customer["recommendation"])

        st.divider()

        st.subheader("Entered Customer Details")

        result = pd.DataFrame({
            "Age": [age],
            "Annual Income (k$)": [income],
            "Spending Score": [score],
            "Predicted Cluster": [cluster]
        })

        st.dataframe(result, use_container_width=True)
        # -----------------------------
# Upload CSV Page
# -----------------------------
else:

    st.title("📁 Bulk Customer Segmentation")

    st.write(
        "Upload a CSV file containing customer data. "
        "The application will automatically assign each customer to a segment."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.subheader("📋 Uploaded Dataset")

            st.dataframe(df, use_container_width=True)

            required_columns = [
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]

            if not all(col in df.columns for col in required_columns):

                st.error(
                    "CSV must contain the following columns:\n"
                    "- Annual Income (k$)\n"
                    "- Spending Score (1-100)"
                )

            else:

                X = df[
                    [
                        "Annual Income (k$)",
                        "Spending Score (1-100)"
                    ]
                ]

                X_scaled = scaler.transform(X)

                df["Predicted Cluster"] = model.predict(X_scaled)

                segment_names = {
                    0: "Balanced Customer",
                    1: "Premium Customer",
                    2: "High Spending Customer",
                    3: "Careful Customer",
                    4: "Budget Customer"
                }

                df["Customer Segment"] = df["Predicted Cluster"].map(segment_names)

                st.success("✅ Customer segmentation completed successfully!")

                st.subheader("📊 Segmented Customers")

                st.dataframe(df, use_container_width=True)

                st.subheader("📈 Customer Segment Distribution")

                counts = df["Customer Segment"].value_counts()

                fig, ax = plt.subplots(figsize=(8,5))

                ax.bar(
                    counts.index,
                    counts.values
                )

                ax.set_xlabel("Customer Segment")
                ax.set_ylabel("Number of Customers")
                ax.set_title("Customer Segment Distribution")

                plt.xticks(rotation=15)

                st.pyplot(fig)

                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="⬇ Download Segmented CSV",
                    data=csv,
                    file_name="customer_segments.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error(f"Error: {e}")
            # -----------------------------
# Footer
# -----------------------------
st.divider()

st.markdown("## 💼 Business Insights")

st.markdown("""
### Why Customer Segmentation?

Customer segmentation helps businesses understand different groups of customers based on their purchasing behavior.

### Benefits
- 🎯 Personalized Marketing
- 💰 Better Sales Strategy
- 📈 Increased Customer Retention
- 🛍 Better Product Recommendations
- 📊 Improved Business Decisions

### Machine Learning Algorithm Used
- K-Means Clustering

### Technologies Used
- Python
- Streamlit
- Scikit-Learn
- Pandas
- NumPy
- Matplotlib

---
Developed as a Machine Learning Project using Customer Segmentation.
""")