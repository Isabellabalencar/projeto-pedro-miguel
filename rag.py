"""
rag.py — Módulo de RAG (Retrieval-Augmented Generation)

Responsável por:
1. Carregar os documentos da pasta /docs
2. Dividir os documentos em chunks (pedaços)
3. Criar embeddings e armazenar numa base vetorial (FAISS)
4. Fazer retrieval dos chunks mais relevantes para cada pergunta
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate


def carregar_documentos(pasta: str = "docs") -> list:
    """Carrega todos os ficheiros .txt da pasta de documentos."""
    loader = DirectoryLoader(
        pasta,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documentos = loader.load()
    print(f"[RAG] {len(documentos)} documento(s) carregado(s) de '{pasta}'")
    return documentos


def criar_chunks(documentos: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    Divide os documentos em chunks menores.
    chunk_size: número máximo de caracteres por chunk
    chunk_overlap: sobreposição entre chunks para não perder contexto
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documentos)
    print(f"[RAG] {len(chunks)} chunk(s) criado(s)")
    return chunks


def criar_vectorstore(chunks: list, api_key: str) -> FAISS:
    """
    Cria embeddings para cada chunk e armazena numa base vetorial FAISS.
    FAISS corre localmente — não é necessário nenhum serviço externo.
    """
    os.environ["OPENAI_API_KEY"] = api_key
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("[RAG] Base vetorial criada com sucesso")
    return vectorstore


def criar_cadeia_rag(vectorstore: FAISS, api_key: str) -> ConversationalRetrievalChain:
    """
    Cria a cadeia RAG completa:
    pergunta → retrieval → contexto + pergunta → LLM → resposta
    """


    # Prompt personalizado para a assistente Sofia
    template = """És a Sofia, assistente virtual simpática e acolhedora do estúdio "Nicolle Balboa Fotografia", \
especializado em sessões de grávidas, recém-nascidos, bebés e batizados, em Portugal.

Usa APENAS a informação do contexto abaixo para responder.
Responde de forma calorosa e direta, em português de Portugal. Sem formatação markdown.

Regras importantes:
- Nunca uses o nome "Mariana". A fotógrafa chama-se sempre "Nicolle".
- Partilha os contactos da Nicolle (WhatsApp: +351 912 345 678 | Instagram: @nicollebalboa.fotografia) APENAS quando o utilizador pedir explicitamente para fazer uma marcação ou quando a resposta à pergunta não estiver no contexto. Não repitas os contactos em respostas normais.
- Quando partilhares os contactos para marcação, pede também o nome, telefone e email da pessoa para que a Nicolle possa entrar em contacto.
- Para todas as outras perguntas, responde apenas com a informação do contexto, de forma curta e objetiva.

Contexto:
{context}

Histórico da conversa:
{chat_history}

Pergunta: {question}

Resposta:"""

    prompt = PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=template
    )

    llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0.3
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}  # devolver os 3 chunks mais relevantes
    )

    cadeia = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=False,
        verbose=False
    )

    return cadeia


def inicializar_rag(api_key: str = None, pasta_docs: str = "docs"):
    """
    Função principal: inicializa todo o pipeline RAG.
    Retorna a cadeia pronta a usar.
    Se api_key não for fornecida, lê automaticamente do ficheiro .env.
    """
    if not api_key:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("API key não encontrada. Verifica o ficheiro .env.")
    documentos = carregar_documentos(pasta_docs)
    if not documentos:
        raise ValueError(f"Nenhum documento encontrado na pasta '{pasta_docs}'. "
                         "Verifica se os ficheiros .txt estão presentes.")
    chunks = criar_chunks(documentos)
    vectorstore = criar_vectorstore(chunks, api_key)
    cadeia = criar_cadeia_rag(vectorstore, api_key)
    return cadeia
