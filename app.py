from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Cargar variables de entorno
load_dotenv()

# Inicializar aplicación Flask
app = Flask(__name__)

# Cargar modelo y base de datos vectorial UNA SOLA VEZ al iniciar la aplicación
print("Inicializando componentes...")

# Cargar embeddings
embeddings = OpenAIEmbeddings()
print("Embeddings cargados")

# Cargar índice FAISS
vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
print("Índice FAISS cargado")

# Configurar el retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
print("Retriever configurado")

# Inicializar modelo de chat
llm = ChatOpenAI(model="gpt-4o")
print("Modelo ChatOpenAI inicializado")

# Crear cadena RetrievalQA
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever
)
print("Cadena RetrievalQA creada")
print("Sistema listo para recibir consultas!")

@app.route('/webhook', methods=['POST'])
def webhook():
    # Recibir mensaje entrante de Twilio
    incoming_msg = request.values.get('Body', '').strip()
    
    # Invocar la cadena RetrievalQA
    result = qa_chain.invoke({"query": incoming_msg})
    
    # Crear respuesta de Twilio
    resp = MessagingResponse()
    resp.message(result["result"])
    
    return str(resp)

if __name__ == '__main__':
    app.run(debug=True)
