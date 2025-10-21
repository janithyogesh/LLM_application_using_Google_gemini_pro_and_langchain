# Chat with PDF using Google Gemini and Streamlit

A Streamlit web application that allows users to **ask questions from PDF files** using Google's Generative AI (Gemini) and **LangChain**. The app extracts text from PDFs, converts it into embeddings, stores them in a vector database (FAISS), and retrieves relevant answers using similarity search.

---

## Features

- Upload multiple PDF files at once.
- Automatically extract and process PDF content.
- Split large text into smaller chunks for better processing.
- Create embeddings for each text chunk using **Google Generative AI**.
- Store embeddings in **FAISS vector store** for fast similarity search.
- Ask questions about the PDF content and get accurate answers.
- Streamlit interface for easy usage.

---
