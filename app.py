import streamlit as st  # Streamlit library for building web apps
from PyPDF2 import PdfReader  # PyPDF2 library for reading PDF files
from langchain.text_splitter import RecursiveCharacterTextSplitter  # For splitting large text into chunks
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings  # For generating embeddings using Google's Generative AI
import google.generativeai as genai  # Google Generative AI SDK
from langchain.vectorstores import FAISS  # FAISS for vector storage and similarity search
from langchain_google_genai import ChatGoogleGenerativeAI  # Chat model using Google's Generative AI
from langchain.chains.question_answering import load_qa_chain  # Load QA chain from LangChain
from langchain.prompts import PromptTemplate  # Template for custom prompts
from dotenv import load_dotenv  # To load environment variables from .env file

# Load environment variables from .env file
load_dotenv()
# Get Google API key from environment
os.getenv("GOOGLE_API_KEY")
# Configure Google Generative AI with the API key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


# Function to extract text from uploaded PDF files
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)  # Initialize PDF reader
        for page in pdf_reader.pages:  # Loop through all pages
            text += page.extract_text()  # Extract text from each page and append
    return text


# Function to split large text into smaller chunks for embeddings
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,  # Maximum characters in a chunk
        chunk_overlap=1000  # Overlapping characters between chunks for context
    )
    chunks = text_splitter.split_text(text)
    return chunks


# Function to create a FAISS vector store from text chunks
def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")  # Generate embeddings
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)  # Create vector store
    vector_store.save_local("faiss_index")  # Save FAISS index locally


# Function to create a conversational QA chain
def get_conversational_chain():
    # Define prompt template for QA
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
    Context:\n {context}?\n
    Question: \n{question}\n

    Answer:
    """

    # Initialize the chat model
    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.3)

    # Create a PromptTemplate object with input variables
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    # Load the QA chain with the model and prompt
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)

    return chain


# Function to handle user input and generate answer
def user_input(user_question):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")  # Generate embeddings
    # Load the FAISS vector store
    new_db = FAISS.load_local("faiss_index", embeddings)
    # Perform similarity search to get relevant documents
    docs = new_db.similarity_search(user_question)

    # Get QA chain
    chain = get_conversational_chain()

    # Generate response from QA chain
    response = chain(
        {"input_documents": docs, "question": user_question},
        return_only_outputs=True
    )

    print(response)  # Print response in console (optional)
    st.write("Reply: ", response["output_text"])  # Display response in Streamlit app


# Main Streamlit app function
def main():
    st.set_page_config("Chat PDF")  # Set page title
    st.header("Chat with PDF using Gemini")  # Display header

    # User input box for asking questions
    user_question = st.text_input("Ask a Question from the PDF Files")

    # If user submits a question, process it
    if user_question:
        user_input(user_question)

    # Sidebar for PDF upload and processing
    with st.sidebar:
        st.title("Menu:")
        # File uploader for multiple PDFs
        pdf_docs = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)
        # Button to process uploaded PDFs
        if st.button("Submit & Process"):
            with st.spinner("Processing..."):  # Show loading spinner
                raw_text = get_pdf_text(pdf_docs)  # Extract text from PDFs
                text_chunks = get_text_chunks(raw_text)  # Split text into chunks
                get_vector_store(text_chunks)  # Create vector store
                st.success("Done")  # Show success message


# Run the app
if __name__ == "__main__":
    main()
