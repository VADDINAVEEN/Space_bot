from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma

from langchain_community.chat_models import ChatOllama
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory

from langchain.callbacks.tracers.langchain import LangChainTracer
import gradio as gr
import os

from dotenv import load_dotenv
load_dotenv()


# Langsmith configuration
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "SpaceBot")
tracer = LangChainTracer()


# Load PDF and split into chunks
loader = PyPDFLoader("space_exploration.pdf")
document = loader.load()
splitter = CharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=15
)
chunks = splitter.split_documents(document)
print(f"✅ Loaded {len(document)} pages, split into {len(chunks)} chunks.")

# Use Ollama for embeddings
embedding = OllamaEmbeddings(model="granite-embedding:latest")


llm = ChatOllama(model="llama3.2:latest")


prompt = PromptTemplate.from_template(
    "You are SpaceBot, an expert in astronomy and space missions.\n"
    "Context: {context}\n\nQuestion: {question}"
)


db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory="chroma_db"
)

retriever = db.as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
    callbacks=[tracer]
)

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
chat_history = []


def format_history(history):
    return "\n".join([f"{role}: {msg}" for role, msg in history])

def chatbot(user_input):
    response = qa_chain.run(user_input)
    chat_history.append(("You", user_input))
    chat_history.append(("SpaceBot", response))
    return format_history(chat_history)

def clear_chat():
    chat_history.clear()
    return "", ""

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("## 🚀 SpaceBot Chat Interface")
    gr.Markdown("Hello, I am SpaceBot, your guide to space exploration. Ask me about missions or astronomy!")

    with gr.Row():
        input_box = gr.Textbox(label="Ask a question", placeholder="Type your question here...")
    with gr.Row():
        output_box = gr.Textbox(label="Answer", interactive=False, lines=10)

    with gr.Row():
        submit_button = gr.Button("Submit")
        clear_button = gr.Button("Clear History")

    submit_button.click(
        fn=chatbot,
        inputs=input_box,
        outputs=output_box
    )

    clear_button.click(
    fn=clear_chat,
    outputs=[input_box, output_box]
    )

demo.launch()