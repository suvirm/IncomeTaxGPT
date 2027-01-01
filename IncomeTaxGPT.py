import os
import streamlit as st
from langchain.chains import RetrievalQA
from langchain_community.llms import Cohere
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

DB_FAISS_PATH = 'db_faiss_IncomeTax'
COHERE_API_KEY = os.environ.get('COHERE_API_KEY', '')
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
#llm = Cohere(model="command-nightly", cohere_api_key=COHERE_API_KEY)
llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=OPENAI_API_KEY)

def generate_response(query_text):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        #embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        dbFaiss = FAISS.load_local(DB_FAISS_PATH, embeddings)
        # Create retriever interface to retrieve top 4 results of vector search
        retrieverFaiss = dbFaiss.as_retriever(search_kwargs={"k": 6})
        print("Create QA chain")
        qa = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff', retriever=retrieverFaiss, return_source_documents=True)
        res =  qa(query_text)
        answer, docs = res['result'], res['source_documents']
        return  answer, docs

# Page title
st.set_page_config(page_title='⚓️ Gnostic AI:')
st.title(' Virtual Income Tax Consultant')
st.info("Income Tax Legal Helpline")
# Query text
query_text = st.text_area('Enter your query on Income Tax laws:', placeholder = 'Please enter brief facts of your question:', height=250, max_chars=800)
st.info("Developed by Suvir Misra, IRS(IT)👮🏻")
# Form input and query
# an array of response single
result = []

with st.form('myform', clear_on_submit=True):
    
    submitted = st.form_submit_button('Submit', disabled=not(query_text))
    if submitted:
        with st.spinner('Calculating...'):
            print("now generating response")
            response = generate_response(query_text)
            result = response
            

if len(result):
    st.info(result[0])
    #for document in result[1]:
     # words = document.metadata["source"]
      # st.info("Citation text:  '" + document.page_content + "......." ''+ " Citation reference: '" + words + "'",  icon="ℹ️")
