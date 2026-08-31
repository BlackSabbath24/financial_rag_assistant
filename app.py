import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. UI Configuration
st.set_page_config(page_title="Financial Doc AI", page_icon="📈")
st.title("📈 GenAI Financial Document Assistant")
st.write("Upload a financial report (PDF) and ask questions to extract data instantly.")

# Securely input the API key
api_key = st.text_input("Enter your OpenAI API Key", type="password")

if api_key:
    os.environ["OPENAI_API_KEY"] = api_key
    
    # 2. File Uploader
    uploaded_file = st.file_uploader("Upload a PDF Document", type="pdf")
    
    if uploaded_file is not None:
        with st.spinner("Processing document..."):
            # Save uploaded file temporarily so LangChain can load it
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.read())
                temp_pdf_path = temp_file.name

            # 3. Document Loading and Splitting
            loader = PyPDFLoader(temp_pdf_path)
            docs = loader.load()
            
            # Split text into chunks so we don't exceed the LLM context window
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, 
                chunk_overlap=200
            )
            splits = text_splitter.split_documents(docs)

            # 4. Vector Database (Chroma) setup
            embeddings = OpenAIEmbeddings()
            vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
            retriever = vectorstore.as_retriever()

            # 5. Build the Pure LCEL RAG Pipeline
            llm = ChatOpenAI(model="gpt-4o", temperature=0)
            
            system_prompt = (
                "You are a highly accurate financial analyst assistant. "
                "Use the following retrieved context to answer the user's question. "
                "If you don't know the answer based on the context, say that you don't know. "
                "Keep the answer concise and cite financial figures accurately.\n\n"
                "{context}"
            )
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{question}"),
            ])
            
            # Helper function to format the retrieved documents
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)
            
            # Modern LCEL Chain construction (No .chains imports needed!)
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            
            st.success("Document processed successfully! Ready for questions.")
            
            # 6. Chat Interface
            user_query = st.text_input("Ask a question about the document:")
            
            if user_query:
                with st.spinner("Analyzing..."):
                    # Invoke the new chain
                    answer = rag_chain.invoke(user_query)
                    st.write("### Answer:")
                    st.write(answer)
else:
    st.warning("Please enter your OpenAI API key to proceed.")