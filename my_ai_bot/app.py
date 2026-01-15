import streamlit as st
import time
from qdrant_client import QdrantClient
from google import genai
from config import BotConfig

st.set_page_config(page_title="Sherlock Bot", page_icon="🕵️", layout="wide")
st.title("🕵️ Детективне бюро Шерлока Холмса")

@st.cache_resource
def init_clients():
    q_client = QdrantClient(url=BotConfig.QDRANT_URL, api_key=BotConfig.QDRANT_API_KEY)
    g_client = genai.Client(api_key=BotConfig.GOOGLE_API_KEY)
    return q_client, g_client

q_client, g_client = init_clients()

def search_context(query, limit):
    emb_result = g_client.models.embed_content(
        model=BotConfig.EMBEDDING_MODEL,
        contents=query,
        config={'task_type': 'retrieval_query'}
    )
    return q_client.query_points(
        collection_name=BotConfig.COLLECTION_NAME,
        query=emb_result.embeddings[0].values,
        limit=limit
    ).points

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]): st.markdown(m["content"])

if prompt := st.chat_input("Яке ваше запитання?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            time.sleep(1) 
            points = search_context(prompt, 3)
            context = "\n\n".join([p.payload.get('text', '') for p in points])
            
            response = g_client.models.generate_content(
                model=BotConfig.GENERATIVE_MODEL,
                contents=f"Ти Шерлок Холмс. КОНТЕКСТ: {context}\nПИТАННЯ: {prompt}"
            )
            
            ans = response.text
            st.markdown(ans)
            st.session_state.messages.append({"role": "assistant", "content": ans})
        except Exception as e:
            if "429" in str(e):
                st.error("Ліміти вичерпано. Перевірте статус білінгу або зачекайте 60 секунд.")
            else:
                st.error(f"Помилка дедукції: {str(e)}")