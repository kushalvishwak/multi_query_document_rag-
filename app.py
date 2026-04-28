import os
import sys
from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from src.config.settings import settings
from src.pipeline.indexing import PDFIndexBuilder
from src.retrieval.retriever import RAGRetriever
from src.pipeline.rag_pipeline import SimpleRAGPipeline
from src.llm.groq_client import GroqLLM
from src.utils.file_utils import ensure_directory

st.set_page_config(page_title='PDF RAG Assistant', layout='wide')
st.title('📄 PDF RAG Assistant')
st.caption('Upload a PDF, index it through the modular RAG pipeline, and ask context-grounded questions.')

ensure_directory(settings.upload_directory)

if 'index_ready' not in st.session_state:
    st.session_state.index_ready = False
if 'last_uploaded_file' not in st.session_state:
    st.session_state.last_uploaded_file = None

with st.sidebar:
    st.header('Configuration')
    groq_model = st.text_input('Groq model', value=settings.groq_model)
    top_k = st.slider('Top K', min_value=1, max_value=10, value=5)
    min_score = st.slider('Min similarity score', min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    st.markdown('Set `GROQ_API_KEY` in your environment or in a `.env` file.')

uploaded_file = st.file_uploader('Upload a PDF file', type=['pdf'])

if uploaded_file is not None:
    save_path = Path(settings.upload_directory) / uploaded_file.name
    with open(save_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    st.session_state.last_uploaded_file = str(save_path)

    if st.button('Index uploaded PDF', use_container_width=True):
        with st.spinner('Parsing, chunking, embedding, and storing in vector DB...'):
            builder = PDFIndexBuilder()
            chunk_count = builder.build_from_single_pdf(str(save_path), reset_collection=True)
            st.session_state.index_ready = chunk_count > 0
            if st.session_state.index_ready:
                st.success(f'Indexed {chunk_count} chunks from {uploaded_file.name}.')
            else:
                st.error('No content was indexed from the uploaded PDF.')

query = st.text_area('Ask a question about the uploaded PDF', height=120, placeholder='Example: What are the main topics covered in this PDF?')

if st.button('Generate Answer', type='primary', use_container_width=True):
    if not st.session_state.index_ready:
        st.warning('Please upload and index a PDF first.')
    elif not query.strip():
        st.warning('Please enter a question.')
    else:
        try:
            llm = GroqLLM(model_name=groq_model, api_key=os.getenv('GROQ_API_KEY'))
            builder = PDFIndexBuilder()
            retriever = RAGRetriever(builder.vector_store, builder.embedding_manager)
            rag = SimpleRAGPipeline(retriever=retriever, llm=llm)

            with st.spinner('Running retrieval, augmentation, and LLM generation...'):
                result = rag.query(question=query, top_k=top_k, min_score=min_score)

            st.subheader('Answer')
            st.write(result['answer'])

            st.subheader('Sources')
            if result['sources']:
                for idx, src in enumerate(result['sources'], start=1):
                    with st.expander(f"Source {idx}: {src['source']} | page {src['page']} | score {src['score']:.4f}"):
                        st.write(src['preview'])
            else:
                st.info('No sources returned.')

            with st.expander('Retrieved Context'):
                st.write(result.get('context', ''))

        except Exception as exc:
            st.error(f'Error while generating answer: {exc}')
