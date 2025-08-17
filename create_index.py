import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    # Cargar variables de entorno
    load_dotenv()
    print("Variables de entorno cargadas")
    
    # Configurar el directorio de documentos
    documentos_dir = "./Documentos/"
    
    # Cargar todos los archivos PDF
    documents = []
    pdf_files = [f for f in os.listdir(documentos_dir) if f.endswith('.pdf')]
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(documentos_dir, pdf_file)
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        documents.extend(docs)
        print(f"Cargado: {pdf_file}")
    
    print(f"Documentos cargados: {len(documents)} páginas en total")
    
    # Dividir documentos en fragmentos
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    fragments = text_splitter.split_documents(documents)
    print(f"Fragmentos creados: {len(fragments)} fragmentos")
    
    # Crear embeddings
    embeddings = OpenAIEmbeddings()
    print("Creando embeddings...")
    
    # Crear base de datos vectorial FAISS
    vector_store = FAISS.from_documents(fragments, embeddings)
    print("Base de datos vectorial creada")
    
    # Guardar el índice localmente
    vector_store.save_local("faiss_index")
    print("Índice guardado en la carpeta 'faiss_index'")
    
    print("Proceso completado exitosamente!")

if __name__ == '__main__':
    main()
