"""
app.py — Aplicação principal do assistente Sofia
Interface de chat construída com Streamlit
"""

import streamlit as st
from rag import inicializar_rag

# ─── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sofia — Assistente Nicolle Balboa Fotografia",
    page_icon="📷",
    layout="centered"
)

# ─── CSS personalizado ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .header {
        background: linear-gradient(135deg, #1D9E75, #0F6E56);
        padding: 1.2rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .header-text h2 { color: #E1F5EE; margin: 0; font-size: 1.2rem; }
    .header-text p  { color: #9FE1CB; margin: 0; font-size: 0.8rem; }

    .msg-bot {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 16px 16px 16px 4px;
        padding: 10px 14px;
        margin: 6px 0;
        max-width: 80%;
        font-size: 0.92rem;
        line-height: 1.5;
    }
    .msg-user {
        background: #1D9E75;
        color: white;
        border-radius: 16px 16px 4px 16px;
        padding: 10px 14px;
        margin: 6px 0 6px auto;
        max-width: 80%;
        font-size: 0.92rem;
        line-height: 1.5;
        text-align: right;
    }
    .msg-wrap-user { display: flex; justify-content: flex-end; }
    .sugg-label { font-size: 0.78rem; color: #888; margin-bottom: 6px; }
    .footer { text-align: center; color: #bbb; font-size: 0.72rem; margin-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ─── Estado da sessão ──────────────────────────────────────────────────────────
if "historico" not in st.session_state:
    st.session_state.historico = []

if "cadeia_rag" not in st.session_state:
    with st.spinner("A carregar base de conhecimento..."):
        try:
            st.session_state.cadeia_rag = inicializar_rag()
        except Exception as e:
            st.error(f"Erro ao inicializar: {e}\n\nVerifica se o ficheiro .env tem a OPENAI_API_KEY correta.")
            st.stop()

# ─── Cabeçalho ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header">
    <div style="font-size:2rem">📷</div>
    <div class="header-text">
        <h2>Sofia — Assistente Virtual</h2>
        <p>Nicolle Balboa Fotografia · Grávidas · Newborn · Bebés · Batizados</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Mensagem de boas-vindas ───────────────────────────────────────────────────
st.markdown(
    '<div class="msg-bot">Olá! Sou a Sofia, assistente virtual do estúdio da Nicolle Balboa Fotografia 😊 '
    'Como posso ajudar?</div>',
    unsafe_allow_html=True
)

# ─── Histórico de mensagens ────────────────────────────────────────────────────
for pergunta, resposta in st.session_state.historico:
    st.markdown(
        f'<div class="msg-wrap-user"><div class="msg-user">{pergunta}</div></div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="msg-bot">{resposta}</div>',
        unsafe_allow_html=True
    )

# ─── Sugestões rápidas (só no início) ─────────────────────────────────────────
if not st.session_state.historico:
    st.markdown('<p class="sugg-label">Sugestões de perguntas:</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    sugestoes = [
        "Quais os pacotes de gravidez e preços?",
        "Como funciona o Smash the Cake?",
        "Qual é a política de cancelamento?",
        "O que devo vestir para a sessão?"
    ]
    for i, sugg in enumerate(sugestoes):
        col = col1 if i % 2 == 0 else col2
        if col.button(sugg, key=f"sugg_{i}", use_container_width=True):
            st.session_state.enviar_pergunta = sugg

# ─── Caixa de input ────────────────────────────────────────────────────────────
with st.form("form_chat", clear_on_submit=True):
    pergunta = st.text_input(
        "Mensagem",
        placeholder="Escreve a tua pergunta aqui...",
        label_visibility="collapsed"
    )
    enviar = st.form_submit_button("Enviar ➤", type="primary", use_container_width=True)

# ─── Processar pergunta (texto ou sugestão) ────────────────────────────────────
pergunta_final = ""
if enviar and pergunta.strip():
    pergunta_final = pergunta.strip()
elif "enviar_pergunta" in st.session_state:
    pergunta_final = st.session_state.pop("enviar_pergunta")

if pergunta_final:
    with st.spinner("Sofia está a responder..."):
        try:
            resultado = st.session_state.cadeia_rag.invoke({
                "question": pergunta_final,
                "chat_history": st.session_state.historico
            })
            st.session_state.historico.append((pergunta_final, resultado["answer"]))
            st.rerun()
        except Exception as e:
            st.error(f"Erro ao gerar resposta: {e}")

# ─── Limpar conversa ───────────────────────────────────────────────────────────
if st.session_state.historico:
    if st.button("🗑 Limpar conversa"):
        st.session_state.historico = []
        st.rerun()

# ─── Rodapé ────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">Construído com LangChain + Streamlit · Nicolle Balboa Fotografia</div>',
    unsafe_allow_html=True
)
