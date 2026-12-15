<div align="center">

# 🎓 NPTEL IIoT Exam Accelerator (RAG)

**A grounded study assistant for NPTEL lecture PDFs: cited answers to conceptual doubts and auto-generated 5-question mock tests.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://nptel-rag-mock-test-generator-nfxvbfjmgtbsbrjvp4r5lb.streamlit.app)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![SentenceTransformers](https://img.shields.io/badge/all--MiniLM--L6--v2-SentenceTransformers-orange)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini%202.5-4285F4?logo=googlegemini&logoColor=white)

### 🚀 [Open the live app →](https://nptel-rag-mock-test-generator-nfxvbfjmgtbsbrjvp4r5lb.streamlit.app)

</div>

---

## Contents

[What it does](#what-it-does) · [Demo](#demo) · [Example output](#example-output) · [Architecture](#architecture) · [Repository structure](#repository-structure) · [Tech stack](#tech-stack) · [Design decisions](#design-decisions) · [Run locally](#run-locally) · [Deployment](#deployment) · [Known limitations](#known-limitations)

---

## What it does

Upload NPTEL lecture PDFs in the sidebar, click **Index New PDFs** (the app confirms with *Slides indexed successfully!*), then choose a mode:

| Tab | Behaviour |
|---|---|
| **Ask a Conceptual Doubt** | Answers a question from retrieved slide content only. Each point ends with a citation: `[Slide Source: <file>, Page: <n>]`. |
| **5-Question NPTEL Mock Test** | Takes a topic or week (e.g. *Industrial Sensors & Actuators*) and returns 5 exam-level MCQs, each with the correct answer, an explanation and a slide source. |

Retrieval is grounded in your own PDFs, so every answer can be traced back to a file and page.

---

## Demo

<table>
  <tr>
    <td width="50%"><b>1. Upload and index PDFs</b><br><img src="assets/upload-index.png" alt="Upload and index PDFs"></td>
    <td width="50%"><b>2. Cited answer to a conceptual doubt</b><br><img src="assets/qa-citations.png" alt="Cited answer with slide sources"></td>
  </tr>
  <tr>
    <td width="50%"><b>3. Mock test: topic input and Question 1</b><br><img src="assets/mock-test-start.png" alt="Mock test generation"></td>
    <td width="50%"><b>4. Mock test: Question 2 with answer, explanation, citation</b><br><img src="assets/mock-test-q2.png" alt="Mock test question 2 with citation"></td>
  </tr>
</table>



---

## Example output

Both outputs below come from `week-1.pdf.pdf` indexed in the live app.

**Ask a Conceptual Doubt:** *explain mqtt*

> **Quality of Service (QoS):** MQTT's QoS is maintained across two separate transactions.
> 1. **First transaction:** Publishing client → MQTT Server (the publishing client sets the QoS level) `[Slide Source: week-1.pdf.pdf, Page: 107]`
> 2. **Second transaction:** MQTT Server → Subscribing Client (the subscriber sets the QoS level) `[Slide Source: week-1.pdf.pdf, Page: 107]`

**5-Question Mock Test:** topic *mqtt*, Question 2

> **On which framework and architecture does MQTT operate?**
> A) Request/Response on UDP · B) Peer-to-Peer on OSI · **C) Publish/Subscribe on TCP/IP** · D) Master/Slave on HTTP
>
> **Explanation:** the slides state that MQTT works on the Publish/Subscribe framework on top of TCP/IP.
> **Citation:** `[Slide Source: week-1.pdf.pdf, Page: 105]`

---

## Architecture

```mermaid
flowchart LR
    A["NPTEL PDFs (Streamlit upload)"] --> B["Extract text per page"]
    B --> C["SentenceTransformers all-MiniLM-L6-v2"]
    C --> D[("SQLite: text, source, page, embedding BLOB")]
    Q["User question or topic"] --> E["Query embedding"]
    E --> F["NumPy cosine similarity"]
    D --> F
    F --> G["Top matching slide chunks"]
    G --> H["Cloud LLM call: Gemini 2.5"]
    H --> I["Cited answer or 5-MCQ mock test in Streamlit"]
```

1. **Ingest:** PDFs are read page by page; each chunk keeps its source file and page number.
2. **Embed:** chunks are encoded with `all-MiniLM-L6-v2` (384-dimensional vectors).
3. **Store:** text, metadata and the embedding are saved in SQLite, the embedding as a `BLOB`.
4. **Retrieve:** the query is embedded with the same model and ranked against stored vectors by NumPy cosine similarity.
5. **Generate:** the best-matching chunks go to the cloud LLM with instructions to answer only from that context and cite sources.
6. **Present:** Streamlit renders the cited answer or formatted MCQs.

---

## Repository structure

```text
nptel-rag-mock-test-generator/
├── app.py                # Streamlit UI: sidebar upload, Index New PDFs, Q&A and mock-test tabs
├── step2_database.py     # SQLite BLOB embeddings, SentenceTransformers all-MiniLM-L6-v2, NumPy cosine retrieval
├── step3_cloud_api.py    # Cloud LLM (Gemini 2.5) calls for grounded answers and mock tests
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── secrets.toml.example
├── assets/               # screenshots and video thumbnail
├── LICENSE
└── README.md
```

---

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python |
| UI and hosting | Streamlit, Streamlit Community Cloud |
| Embeddings | SentenceTransformers `all-MiniLM-L6-v2` |
| Vector store | SQLite, embeddings stored as `BLOB` |
| Similarity search | NumPy cosine similarity |
| LLM | Gemini 2.5 via cloud API |
| Content | NPTEL IIoT lecture PDFs |

---

## Design decisions

- **SQLite + NumPy instead of a hosted vector DB:** the corpus is a handful of course PDFs, so exact search is fast and needs no extra infrastructure.
- **Same embedding model for indexing and querying:** avoids mismatched vector spaces.
- **Citations travel with the data:** file and page metadata are stored per chunk, so answers stay traceable.
- **LLM call isolated in `step3_cloud_api.py`:** the provider can change without touching retrieval or UI.
- **Readable failures:** upstream API errors (such as `503 UNAVAILABLE`) are shown as a message rather than crashing the app.

---

## Run locally

```bash
git clone https://github.com/shreerupa693/nptel-rag-mock-test-generator.git
cd nptel-rag-mock-test-generator
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your API key
streamlit run app.py
```

---

## Deployment

Hosted on **Streamlit Community Cloud** from the `main` branch. The API key is set in *App settings → Secrets* and is never committed.

---

## Known limitations

- Streamlit Cloud storage is ephemeral, so PDFs need re-indexing after the app restarts.
- Exact brute-force search suits course-sized corpora, not very large ones.
- Scanned (image-only) slides need OCR, which is not included.
- LLM provider load can cause temporary `503` errors.

---

<sub>Built by [@shreerupa693](https://github.com/shreerupa693). Educational project; NPTEL material belongs to its authors and is not redistributed here.</sub>
