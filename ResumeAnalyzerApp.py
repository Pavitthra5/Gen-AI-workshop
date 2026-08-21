import streamlit as st 
from utils import extract_pdf, create_vector_text

from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document


st.set_page_config(page_title= "Placement RAG")
st.title("Resume Analyzer AI")

resume_file = st.file_uploader("Uploader Resume(PDF)", type=["pdf"])
jd_text = st.text_area("Paste Job description")

if st.button("Analyze"):
    if resume_file and jd_text:
        #Extract Resume
        resume_text = extract_pdf(resume_file)

        #Combine Resume and JD
        combine_text = resume_text + "\n\n" + jd_text

        #Create vector store
        vectorstore = create_vector_text(combine_text)
        retriever = vectorstore.as_retriever()

        #Load and integrate ollama LLM models
        llm = OllamaLLM(model="gemma2:2b")

        #Prompt template design
        prompt = ChatPromptTemplate.from_template("""
        You are an AI placement coach for Placement services. Be precise and detailed.
        Don't be overly friendly but give respect.
        Point out the mistakes and give at least 5 points to improve the mistake that is done.
        Guve precise to the point improvements instead of vague answers.

        Context:
        {context}

        Question:
        {question}

        Provide
        1. Skills Gap Analysis
        2. Missing Technology
        3. ATS Score (0-100)
        4. 10 technical interview questions
        5. Resume Improvement Suggestions

        """)

        chain = (
            {
                "context": retriever,
                "question": RunnablePassthrough()
            }
            | prompt # '|' is the logical OR operator 
            | llm
            | StrOutputParser()
        )

        response = chain.invoke("Analyze resume against job description")

        st.subheader("Analysis Result ")
        st.write(response)
    else:
        st.warning("Please upload your Resume and Job Description" )