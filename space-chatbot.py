from langchain_ollama import ChatOllama  
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain.chains import RetrievalQA
import uuid, os, gradio as gr

# Initialize the chat history
store = {}

def load_vectore_store():
    index_path = "space_missions"
    if os.path.exists(f"{index_path}/index.faiss"):
        vector_store = FAISS.load_local(
            "space_missions",
            OllamaEmbeddings(model="granite-embedding:latest"),
            allow_dangerous_deserialization=True
        )
    else:
        loader = PyPDFLoader('Space_Exploration.pdf')
        documents = loader.load() 

        splitter = CharacterTextSplitter(chunk_size=120, chunk_overlap=15)
        chunks = splitter.split_documents(documents)

        vector_store = FAISS.from_documents(
            chunks,
            embedding=OllamaEmbeddings(model="granite-embedding:latest"),
        )
        vector_store.save_local(index_path)
    return vector_store

vector_store = load_vectore_store()
retriever = vector_store.as_retriever()

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

def clear_history(session_id):
    if session_id in store:
        del store[session_id]  
    return "All previous chat history has been cleared.", None, session_id  

def chat_bot(user_input, history_state, session_id=str(uuid.uuid4()),creativity=0.6):
    if user_input is None or user_input.strip() == "":
        return "Hello! 😊 Please ask a question.", history_state, session_id

    llm = ChatOllama(model ="llama3.2:latest",temperature=creativity)
    
    prompt = ChatPromptTemplate.from_messages([
            ("system", "You are the friendly and helpful assistant. Use the following context to help answer the user's question."),
            ("system", "{context}"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
    ])

    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=False
    )

    full_chain = RunnableWithMessageHistory(
        runnable=rag_chain,
        get_session_history=get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    result = full_chain.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}},
    )

    response = result["result"]

    if history_state is None:
        history_state = []
    history_state.append((user_input, response))
    
    return response, history_state, session_id


with gr.Blocks(css="""
    .centered-container {
        max-width: 800px;
        margin: auto;
        padding: 20px;
    }
    .send-btn svg {
        height: 24px;
        width: 24px;
        margin-top: 4px;
    }
""") as demo:
    with gr.Column(elem_classes="centered-container"):
        gr.Markdown("## 🤖 Space Bot — Your AI Assistant", elem_id="title")
        output_box = gr.Textbox(label="Chat",interactive=False)
        history_state = gr.State([])
        session_id = gr.State(str(uuid.uuid4()))

        
        with gr.Row():
            input_box = gr.Textbox(placeholder="Type your message here...", show_label=False, scale=10)
            send_icon = gr.Button(value="Submit", scale=1, elem_classes="send-btn")  # send icon
        creativity = gr.Slider(minimum=0, maximum=1, value=0.6, step=0.1, label="Creativity", info="Adjust how creative the AI's answers are")
        clear_button = gr.Button("🧹 Clear chat")

        # Actions
        send_icon.click(
            fn=chat_bot,  
            inputs=[input_box, history_state, session_id, creativity],       
            outputs=[output_box, history_state, session_id]
        )

        clear_button.click(
            fn=clear_history,
            inputs=session_id,
            outputs=[output_box, history_state, session_id]
        )

if __name__ == "__main__":
    demo.launch()  