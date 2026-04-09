import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Load data and model
kmeans = pickle.load(open('kmeans_model.pkl', 'rb'))
data = pickle.load(open('full_data.pkl', 'rb'))

st.title("📊 Customer Segmentation Dashboard")

st.markdown("### Analyze customer groups based on income and spending")

# ---------------- INPUT ----------------
st.sidebar.header("Enter Customer Data")

income = st.sidebar.slider("Annual Income (k$)", 0, 100, 50)
spending = st.sidebar.slider("Spending Score (1-100)", 0, 100, 50)

# ---------------- PREDICTION ----------------
input_df = pd.DataFrame([[income, spending]], columns=['Annual Income (k$)', 'Spending Score (1-100)'])
cluster = kmeans.predict(input_df)[0]

# ---------------- CLUSTER LABEL ----------------
def get_label(cluster):
    if cluster == 0:
        return "High Spenders"
    elif cluster == 1:
        return "Low Value Customers"
    elif cluster == 2:
        return "Impulsive Buyers"
    elif cluster == 3:
        return "Average Customers"
    else:
        return "Premium Customers"

label = get_label(cluster)

st.subheader("Prediction Result")
st.success(f"Customer belongs to: {label}")

# ---------------- VISUALIZATION ----------------
st.subheader("Customer Segments Visualization")

fig, ax = plt.subplots()

# Plot all data
ax.scatter(data['Annual Income (k$)'], data['Spending Score (1-100)'], c=data['Cluster'])

# Highlight user point
ax.scatter(income, spending, color='red', s=200, label="Your Input")

ax.set_xlabel("Income")
ax.set_ylabel("Spending Score")
ax.legend()

st.pyplot(fig)

# ---------------- INSIGHTS ----------------
st.subheader("Business Insights")

st.write("""
- Premium customers generate highest revenue  
- High spending customers should be targeted for retention  
- Low value customers contribute less to revenue  
- Marketing strategies can be customized based on customer segments  
""")