import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()  # This loads the variables from your .env file
api_key = os.getenv("GEMINI_API_KEY")

model = genai.GenerativeModel("gemini-2.5-flash-lite")

st.set_page_config(page_title="CSV Explorer", page_icon="📊", layout="wide")

st.title("CSV Data Explorer")
st.write("Upload a CSV file to explore your data.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, header=0)
    st.success(f"File uploaded! {df.shape[0]} rows and {df.shape[1]} columns.")
    st.dataframe(df)

    # Stats section
    st.subheader("📈 Data Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Rows", df.shape[0])

    with col2:
        st.metric("Total Columns", df.shape[1])

    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())

    st.write("**Column Statistics:**")
    st.dataframe(df.describe())

    # Chart section
    st.subheader("📊 Visualise Data")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if len(numeric_cols) == 0:
        st.warning("No numeric columns found for charting.")
    else:
        selected_col = st.selectbox("Select a column to visualise", numeric_cols)
        chart_type = st.selectbox("Select chart type", ["Histogram", "Bar Chart", "Line Chart"])

        if chart_type == "Histogram":
            fig, ax = plt.subplots()
            ax.hist(df[selected_col].dropna(), bins=20, color="hotpink", edgecolor="black")
            ax.set_xlabel(selected_col)
            ax.set_ylabel("Frequency")
            st.pyplot(fig)

        elif chart_type == "Bar Chart":
            st.bar_chart(df[selected_col].value_counts())

        elif chart_type == "Line Chart":
            st.line_chart(df[selected_col].reset_index(drop=True))
            # Text column charts
    st.subheader("📊 Visualise Text Columns")

    text_cols = df.select_dtypes(include="object").columns.tolist()

    if len(text_cols) == 0:
        st.warning("No text columns found.")
    else:
        selected_text_col = st.selectbox("Select a text column to visualise", text_cols)

        value_counts = df[selected_text_col].value_counts()

        # Only show top 15 to avoid overcrowding
        if len(value_counts) > 15:
            st.info(f"Showing top 15 most common values out of {len(value_counts)} unique values.")
            value_counts = value_counts.head(15)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(value_counts.index, value_counts.values, color="hotpink", edgecolor="black")
        ax.set_xlabel(selected_text_col)
        ax.set_ylabel("Count")
        ax.set_xticklabels(value_counts.index, rotation=45, ha="right")
        st.pyplot(fig)
    # Gemini Q&A section
    st.subheader("🤖 Ask AI About Your Data")

    question = st.text_input("Ask a question about your data in plain English")

    if question:
        with st.spinner("Thinking..."):
            # Convert dataframe to string summary for Gemini
            data_summary = df.head(50).to_string()

            prompt = f"""
You are a data analyst. Here is a dataset:

{data_summary}

Answer this question about the data: {question}

Give a clear, concise answer in plain English.
"""
            response = model.generate_content(prompt)
            st.write("**Answer:**")
            st.write(response.text)

else:
    st.info("Please upload a CSV file to get started.")