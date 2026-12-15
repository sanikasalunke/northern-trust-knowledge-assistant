# Northern Trust Knowledge Assistant

A simple Retrieval-Augmented Generation (RAG) application built using LangChain, FAISS, Hugging Face embeddings, and Google Gemini.

The project allows users to ask questions about Northern Trust's services and receive answers grounded in the provided knowledge base.

## Tech Stack

- Python
- LangChain
- FAISS (Vector Database)
- Hugging Face Sentence Transformers
- Google Gemini API
- Google Colab

## Project Workflow

1. Load and process the knowledge base.
2. Split documents into smaller chunks.
3. Generate embeddings using Hugging Face.
4. Store embeddings in FAISS.
5. Retrieve relevant chunks based on user queries.
6. Pass retrieved context to Gemini to generate grounded answers.

## Evaluation

The project includes:

- Context Precision and Recall
- Faithfulness and Hallucination Evaluation
- Answer Relevancy and Correctness
- Average and P95 Latency
- API Success and Error Rates

## How to Run

1. Clone this repository.
2. Open `Northern_Trust_Knowledge_Assistant.ipynb` in Google Colab.
3. Install the required dependencies.
4. Add your Google Gemini API key when prompted.
5. Run the notebook cells sequentially and start asking questions.
