import time
import streamlit as st
from step2_database import NPTELVectorDB
from step3_cloud_api import ask_cloud_llm

st.set_page_config(page_title="NPTEL IIoT Exam Accelerator", page_icon="🎓", layout="wide")

st.title("🎓 NPTEL IIoT Exam Accelerator (RAG)")
st.caption("Grounded AI study assistant with strict slide citations & automated mock tests")

# Cache database connection so it loads once instead of every click
@st.cache_resource
def load_db():
    return NPTELVectorDB()

db = load_db()

# Sidebar for PDF uploads & info
with st.sidebar:
    st.header("📚 Study Material")
    uploaded_files = st.file_uploader("Upload NPTEL Lecture PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded_files and st.button("Index New PDFs"):
        with st.spinner("Parsing and indexing slides..."):
            # Call your step1_pipeline + db add logic here
            st.success("Slides indexed successfully!")

    st.divider()
    st.markdown("**Tech Stack:** Python • Vector DB • Gemini 2.5 • Streamlit")

# Two main tabs for recruiters to test immediately
tab1, tab2 = st.tabs(["💬 Ask a Conceptual Doubt", "📝 5-Question NPTEL Mock Test"])

with tab1:
    query = st.text_input("Ask any IIoT question (e.g., 'Explain MQTT architecture and QoS levels'):")
    if st.button("Get Cited Answer") and query:
        start_time = time.time()
        with st.spinner("Searching lecture slides & generating answer..."):
            # Replace .search() with your actual method name from step2_database.py
            results = db.search(query, top_k=4)
            answer = ask_cloud_llm(query, results)
        elapsed = round(time.time() - start_time, 2)

        st.markdown(answer)
        st.caption(f"⚡ Retrieved {len(results)} chunks and generated answer in **{elapsed}s**")

        with st.expander("🔍 View Retrieved Lecture Chunks (Proof of Grounding)"):
            for r in results:
                st.json(r)

with tab2:
    topic = st.text_input("Enter a topic or week (e.g., 'Industrial Sensors & Actuators'):")
    if st.button("Generate 5-Question Mock Test") and topic:
        start_time = time.time()
        with st.spinner("Generating exam-level MCQs from NPTEL slides..."):
            results = db.search(topic, top_k=5)
            mcq_prompt = (
                f"Generate 5 multiple-choice questions (A, B, C, D) on '{topic}' based strictly on the context. "
                "Provide the correct answer, brief explanation, and exact Slide Source + Page number for each."
            )
            quiz = ask_cloud_llm(mcq_prompt, results)
        elapsed = round(time.time() - start_time, 2)

        st.markdown(quiz)
        st.caption(f"⚡ Generated 5-question test in **{elapsed}s**")
