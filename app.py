import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# PAGE CONFIG
# ----------------------------

st.set_page_config(
    page_title="SmartHire AI",
    page_icon="🤖",
    layout="centered"
)

# ----------------------------
# DATASET
# ----------------------------

jobs = pd.DataFrame({

    "Job_Title":[
        "Data Scientist",
        "Data Analyst",
        "ML Engineer",
        "AI Engineer",
        "Software Engineer",
        "Data Engineer",
        "Backend Developer",
        "Cloud Engineer",
        "Cyber Security Analyst",
        "Business Analyst"
    ],

    "Skills":[
        "Python Machine Learning Pandas Numpy",
        "SQL Excel Power BI Python",
        "Python Scikit Learn Machine Learning",
        "Python Deep Learning TensorFlow",
        "Java OOP DBMS Operating Systems",
        "Python SQL Spark Hadoop",
        "Python Django Flask SQL",
        "AWS Docker Kubernetes Linux",
        "Networking Security Linux SIEM",
        "Excel SQL Power BI Communication"
    ]
})

# ----------------------------
# HEADER
# ----------------------------

st.title("🤖 SmartHire AI")

st.markdown(
"""
### AI Based Job Recommendation System

Enter your skills and get the most suitable job recommendations instantly.

"""
)

st.divider()

# ----------------------------
# INPUT
# ----------------------------

user_skills = st.text_input(
    "💻 Enter Your Skills",
    placeholder="Example: Python SQL Machine Learning"
)

# ----------------------------
# BUTTON
# ----------------------------

if st.button("🔍 Recommend Jobs"):

    if user_skills.strip() == "":
        st.warning("Please enter your skills.")
    else:

        tfidf = TfidfVectorizer()

        all_skills = jobs["Skills"].tolist()
        all_skills.append(user_skills)

        matrix = tfidf.fit_transform(all_skills)

        user_vector = matrix[-1]
        job_vectors = matrix[:-1]

        similarity = cosine_similarity(
            user_vector,
            job_vectors
        )

        scores = similarity.flatten()

        recommended = scores.argsort()[::-1]

        st.success("Top Job Recommendations")

        for i in recommended[:5]:

            job = jobs.iloc[i]["Job_Title"]

            skill = jobs.iloc[i]["Skills"]

            match = round(scores[i] * 100, 2)

            st.markdown(
                f"""
### 💼 {job}

**Required Skills:** {skill}

**Match Score:** {match}%
"""
            )

            st.progress(match / 100)

            st.divider()

# ----------------------------
# FOOTER
# ----------------------------

st.caption("Built using Python • Streamlit • TF-IDF • Cosine Similarity")