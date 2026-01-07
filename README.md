# Gemini RAG Streamlit App

A simple RAG (Retrieval-Augmented Generation) application using Google Gemini, LangChain, and Streamlit.

## Features
- Upload PDF, DOCX, or TXT files.
- Index documents using Google Gemini Embeddings and FAISS.
- Ask questions and get answers based *only* on the uploaded documents.
- View source citations.

## Prerequisites
- Python 3.9+
- A Google Cloud API Key with access to Gemini (Generative AI).

## Setup

1.  **Clone the repository** (if you haven't already):
    ```bash
    git clone https://github.com/vijaykushwaha-03/RAG-simple-.git
    cd RAG-simple-
    ```

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure API Key**:
    - Rename `.env` (if it exists) or create a new one.
    - Add your key: `GOOGLE_API_KEY=your_actual_key_here`
    - Alternatively, you can enter the key in the sidebar of the app.

## Running the App

```bash
streamlit run app.py
```

## Usage
1.  Enter your API Key in the sidebar.
2.  Upload your documents.
3.  Click **Index Documents**.
4.  Ask questions in the chat!
