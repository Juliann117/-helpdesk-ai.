
import streamlit as st
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page settings
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💻",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "Welcome to HelpDesk AI! This app uses machine learning "
    "to sort support requests into Technology, Billing, "
    "or Account Access."
)

st.write("---")


# Load the CSV file
@st.cache_data
def load_data(csv_contents):
    from io import StringIO
    return pd.read_csv(StringIO(csv_contents))


# Train and evaluate the AI model
@st.cache_resource
def train_model(csv_contents):

    from io import StringIO
    data = pd.read_csv(StringIO(csv_contents))

    required_columns = ["request", "category"]

    # Check required columns
    if not all(column in data.columns for column in required_columns):
        raise ValueError(
            "Your CSV must contain request and category columns."
        )

    # Keep only the required columns
    data = data[required_columns].copy()

    # Check missing or blank values
    if data.isnull().any().any():
        raise ValueError(
            "Your CSV contains missing values. Please fix them."
        )

    for column in required_columns:
        data[column] = data[column].astype(str).str.strip()

        if (data[column] == "").any():
            raise ValueError(
                "Your CSV contains blank values. Please fix them."
            )

    # Check exactly 90 requests
    if len(data) != 90:
        raise ValueError(
            "Your CSV must contain exactly 90 requests."
        )

    # Check category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = data["category"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "Your CSV must have 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        data["request"],
        data["category"],
        test_size=0.20,
        random_state=42,
        stratify=data["category"]
    )

    # Build the machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using test data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test), expected_counts


# Find tickets.csv in the same folder as app.py
csv_path = Path(__file__).parent / "tickets.csv"


# Check if the CSV exists
if not csv_path.exists():
    st.error(
        "We could not find tickets.csv. "
        "Please put tickets.csv in the same folder as app.py."
    )
    st.stop()


# Read the existing CSV contents
try:
    csv_contents = csv_path.read_text(encoding="utf-8-sig")

    data = load_data(csv_contents)

    model, accuracy, test_examples, counts = train_model(
        csv_contents
    )

except (ValueError, pd.errors.ParserError, UnicodeError) as error:
    st.error(f"Please check your tickets.csv file: {error}")
    st.stop()

except Exception:
    st.error(
        "Something went wrong while loading the data. "
        "Please check your tickets.csv file."
    )
    st.stop()


# Dataset information
st.header("Dataset Information")

st.write("Your AI model was trained using 90 fictional requests.")

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.write("---")


# Model evaluation
st.header("Model Performance")

st.metric(
    "Test Accuracy",
    f"{accuracy:.1%}"
)

st.write(f"Number of test examples: {test_examples}")

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not measure confidence in an individual prediction."
)

st.write("---")


# Request classification
st.header("Classify a Support Request")

st.write("Type a support request below.")

request = st.text_area(
    "Enter your request:",
    height=180,
    placeholder="Example: My computer keeps freezing."
)

if st.button("Classify Request", type="primary"):

    if not request.strip():
        st.warning("Please enter a request before clicking Classify.")

    else:
        prediction = model.predict([request.strip()])[0]

        st.success("Your request has been classified!")

        st.subheader("Predicted Category")

        st.markdown(f"## {prediction}")


st.write("---")


# Example requests
st.header("Example Requests")

st.write("Try these example requests:")

st.markdown("""
1. **Technology:** My laptop keeps crashing when I open programs.

2. **Billing:** I was charged twice for my monthly subscription.

3. **Account Access:** I forgot my password and cannot sign in.
""")


# How it works
st.write("---")

st.header("How It Works")

st.markdown("""
1. **Practice Data:** The app reads 90 fictional support requests
   from tickets.csv.

2. **Training:** The AI learns patterns in the requests using
   machine learning.

3. **Testing:** The app checks its performance using separate
   test examples.

4. **Prediction:** You enter a new request, and the AI predicts
   its category.
""")


# Important classroom message
st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.caption("HelpDesk AI | Classroom Project")
