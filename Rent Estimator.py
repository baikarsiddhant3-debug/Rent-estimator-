import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

# Add custom CSS for background color
st.markdown("""
    <style>
    body {
        background-color: #f0f8ff;
    }
    .stApp {
        background-color: #A9A9A9;
    }
    </style>
    """, unsafe_allow_html=True)

# Streamlit title with emojis for decoration
st.title("🏠 House Rent Prediction Dashboard 🏘️")

# Load the dataset
data = pd.read_csv(r"C:\Users\siddh\Downloads\House_Rent_Dataset.csv")

# Display basic info in two columns
st.subheader("📊 Dataset Overview")
col1, col2 = st.columns(2)

with col1:
    st.write("#### Sample Data")
    st.dataframe(data.head())

with col2:
    st.write("#### Missing Values")
    st.write(data.isnull().sum())
    
# Descriptive statistics with custom formatting
st.subheader("📈 Descriptive Statistics")
st.write(data.describe())

# Summary statistics with badges
st.write(f"**Mean Rent**: ₹{data.Rent.mean():,.2f}")
st.write(f"**Median Rent**: ₹{data.Rent.median():,.2f}")
st.write(f"**Highest Rent**: ₹{data.Rent.max():,.2f}")
st.write(f"**Lowest Rent**: ₹{data.Rent.min():,.2f}")

# Add a horizontal divider
st.markdown("---")

# Bar chart: Rent in different cities by BHK
st.subheader("🏙️ Rent in Different Cities by BHK")
figure = px.bar(data, x=data["City"], y=data["Rent"], color=data["BHK"], title="Rent in Different Cities by BHK")
st.plotly_chart(figure)

# Bar chart: Rent in different cities by Area Type
st.subheader("🏡 Rent in Different Cities by Area Type")
figure = px.bar(data, x=data["City"], y=data["Rent"], color=data["Area Type"], title="Rent in Different Cities by Area Type")
st.plotly_chart(figure)

# Bar chart: Rent in different cities by Furnishing Status
st.subheader("🛋️ Rent in Different Cities by Furnishing Status")
figure = px.bar(data, x=data["City"], y=data["Rent"], color=data["Furnishing Status"], title="Rent in Different Cities by Furnishing Status")
st.plotly_chart(figure)

# Pie chart: Number of houses available for rent in different cities
st.subheader("🏘️ Number of Houses Available for Rent in Different Cities")
cities = data["City"].value_counts()
fig = go.Figure(data=[go.Pie(labels=cities.index, values=cities.values, hole=0.5)])
fig.update_layout(title_text='Number of Houses Available for Rent')
st.plotly_chart(fig)

# Pie chart: Preference of tenants in India
st.subheader("👨‍👩‍👦 Tenant Preferences in India")
tenant = data["Tenant Preferred"].value_counts()
fig = go.Figure(data=[go.Pie(labels=tenant.index, values=tenant.values, hole=0.5)])
fig.update_layout(title_text='Tenant Preferences in India')
st.plotly_chart(fig)

# Manually mapping categorical variables to numeric values
data["Area Type"] = data["Area Type"].map({"Super Area": 1, "Carpet Area": 2, "Built Area": 3})
data["City"] = data["City"].map({"Mumbai": 4000, "Chennai": 6000, "Bangalore": 5600, "Hyderabad": 5000, "Delhi": 1100, "Kolkata": 7000})
data["Furnishing Status"] = data["Furnishing Status"].map({"Unfurnished": 0, "Semi-Furnished": 1, "Furnished": 2})
data["Tenant Preferred"] = data["Tenant Preferred"].map({"Bachelors/Family": 2, "Bachelors": 1, "Family": 3})

# Prepare data for the model
x = np.array(data[["BHK", "Size", "Area Type", "City", "Furnishing Status", "Tenant Preferred", "Bathroom"]])
y = np.array(data[["Rent"]])

# Train-test split
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.10, random_state=42)

# Train a Gradient Boosting model
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(xtrain, ytrain.ravel())

# Add a separator line
st.markdown("---")

# User input for house details
st.subheader("🔍 Predict House Rent")
a = st.number_input("Number of BHK", min_value=1, max_value=10, step=1)
b = st.number_input("Size of the House (in sq. ft.)", min_value=100)

# Collect user input for categorical features using the mapped values
c = st.selectbox("Area Type (Super Area: 1, Carpet Area: 2, Built Area: 3)", options=[1, 2, 3])
d = st.selectbox("City (Mumbai: 4000, Chennai: 6000, Bangalore: 5600, Hyderabad: 5000, Delhi: 1100, Kolkata: 7000)", 
                 options=[4000, 6000, 5600, 5000, 1100, 7000])
e = st.selectbox("Furnishing Status (Unfurnished: 0, Semi-Furnished: 1, Furnished: 2)", options=[0, 1, 2])
f = st.selectbox("Tenant Type (Bachelors: 1, Bachelors/Family: 2, Family: 3)", options=[1, 2, 3])
g = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1)

# Prepare user input data for prediction
features = np.array([[a, b, c, d, e, f, g]])

# Prediction
if st.button("🔮 Predict Rent"):
    predicted_rent = model.predict(features)

    # Set a lower bound to avoid unrealistic predictions
    min_rent = data["Rent"].min()
    predicted_rent = max(min_rent, predicted_rent[0])

    st.success(f"Predicted Rent: ₹{predicted_rent:,.2f}")

    # Add a celebratory emoji
    st.balloons()
