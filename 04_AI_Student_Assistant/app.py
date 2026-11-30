import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Student Assistant", page_icon="💬", layout="wide")
st.title("💬 AI-Powered Student Assistance System")
st.caption("A6 Project | AI For Everyone | Uttam Kumar Gupta | 24TEC2CS")
st.info("Prototype type: local knowledge-base retrieval using TF-IDF and cosine similarity. This is not a generative AI chatbot and does not access university systems.")

faq = [
    ("What is the objective of the A6 project?",
     "The A6 project demonstrates subject-related learning through a project report, presentation and working demonstration. Follow the latest instructions issued by your department."),
    ("What should a project report contain?",
     "A project report commonly includes a cover page, certificate, declaration, acknowledgement, abstract, contents, introduction, literature review, proposed system, design, implementation, testing, conclusion, references and appendix, as required by the department guidelines."),
    ("What is DAA?",
     "Design and Analysis of Algorithms studies algorithm design techniques and evaluates correctness, time complexity and space complexity. Examples include sorting, searching, divide and conquer and graph algorithms."),
    ("What is computer networking?",
     "Computer networking connects devices so they can exchange data and share resources. Important concepts include LAN, IP addressing, routing, switching, DNS, DHCP, TCP and UDP."),
    ("What is supervised machine learning?",
     "Supervised machine learning trains a model using labelled examples. Regression predicts a numeric value, while classification predicts a category."),
    ("What is the difference between regression and classification?",
     "Regression predicts a continuous numerical value, such as a score. Classification predicts a discrete label, such as a category or class."),
    ("What is artificial intelligence?",
     "Artificial intelligence is a broad field concerned with systems that perform tasks associated with capabilities such as reasoning, prediction, perception or language processing."),
    ("What is the difference between AI and machine learning?",
     "AI is the broader field. Machine learning is one approach within AI in which systems learn patterns from data."),
    ("What is a project demonstration?",
     "A project demonstration is a live walkthrough of the working application or simulation. It should show inputs, processing, outputs, test cases and known limitations."),
    ("How do I prepare for a viva?",
     "Be ready to explain the problem statement, objectives, architecture, technologies, algorithms, dataset or test inputs, results, limitations and your own contribution. Practise running the project without relying only on slides.")
]
questions=[x[0] for x in faq]
answers=[x[1] for x in faq]
vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2))
matrix=vectorizer.fit_transform(questions)

st.subheader("Ask a question")
query=st.text_input("Enter your academic question",placeholder="Example: What is the difference between regression and classification?")
threshold=st.slider("Minimum similarity threshold",0.0,1.0,0.18,0.01)
if st.button("Find answer",type="primary") and query.strip():
    qv=vectorizer.transform([query])
    scores=cosine_similarity(qv,matrix).flatten()
    best=int(scores.argmax())
    score=float(scores[best])
    st.write(f"Retrieval similarity: **{score:.3f}**")
    if score >= threshold:
        st.success(answers[best])
        st.caption(f"Matched knowledge-base entry: {questions[best]}")
    else:
        st.warning("I could not find a sufficiently similar approved FAQ entry. Please rephrase your question or contact your faculty/department for an authoritative answer.")
st.divider()
st.subheader("Available knowledge-base topics")
st.dataframe(pd.DataFrame({"Question":questions}),hide_index=True,use_container_width=True)
st.subheader("How this prototype works")
st.markdown("""
1. Questions in the local FAQ form a small knowledge base.
2. TF-IDF converts text into numerical vectors.
3. Cosine similarity compares the user's question with stored questions.
4. The closest answer is returned only if it crosses the selected threshold.
5. Otherwise, the system falls back instead of inventing an answer.
""")
st.caption("The FAQ is sample content for demonstration. Replace it only with department-approved and current information before real use.")
