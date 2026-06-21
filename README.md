# Assistente Sofia — Nicolle Balboa Fotografia

Assistente virtual de atendimento a clientes para estúdio de fotografia, construído com **RAG (Retrieval-Augmented Generation)**, **LangChain** e **Streamlit**.

O assistente responde a dúvidas dos clientes (preços, pacotes, políticas, preparação para sessões) com base em documentos reais do negócio.

---

## Estrutura do projeto

```
fotografia_rag/
│
├── app.py                  # Interface de chat (Streamlit)
├── rag.py                  # Pipeline RAG (carregamento, embeddings, retrieval)
├── requirements.txt        # Bibliotecas necessárias
├── README.md               # Este ficheiro
│
└── docs/                   # Base de conhecimento do negócio
    ├── faq.txt             # Perguntas frequentes
    ├── pacotes_politicas.txt  # Preços, pacotes e políticas
    └── preparacao.txt      # Guias de preparação por tipo de sessão
```

---

## Como funciona (RAG)

1. **Carregamento** — os ficheiros `.txt` da pasta `docs/` são lidos automaticamente
2. **Chunking** — os documentos são divididos em pedaços menores (chunks) para melhor precisão
3. **Embeddings** — cada chunk é convertido num vetor numérico pela OpenAI Embeddings
4. **Base vetorial** — os vetores são armazenados localmente com FAISS
5. **Retrieval** — quando o cliente faz uma pergunta, os 3 chunks mais relevantes são recuperados
6. **Geração** — o LLM (GPT-3.5-turbo) recebe a pergunta + os chunks e gera uma resposta

---

## Instalação e execução

### Pré-requisitos

- Python 3.10 ou superior
- Uma API key da OpenAI (obtida em [platform.openai.com/api-keys](https://platform.openai.com/api-keys) - neste momento o projeto tem uma key a funcionar)

### Passo 1 — Clonar ou descarregar o projeto

```bash
# Se tiveres Git:
git clone <url-do-repositório>
cd fotografia_rag

# Ou descomprime o ZIP e entra na pasta
```

### Passo 2 — Criar ambiente virtual (recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Passo 3 — Instalar dependências

```bash
pip install -r requirements.txt
```

### Passo 4 — Configurar a API key

Abre o ficheiro `.env` (no terminal, dentro da diretoria do projeto escrever "nano .env" e substitui o valor pela tua API key da OpenAI (caso seja necessário):

```
OPENAI_API_KEY=sk-...a-tua-key-aqui...
```

> Nunca partilhes este ficheiro nem o envies para o GitHub.

### Passo 5 — Executar a aplicação

```bash
streamlit run app.py
```

O browser abrirá automaticamente em `http://localhost:8501`. A base de conhecimento é carregada automaticamente ao arrancar.

---

## Personalização

Para atualizar a base de conhecimento do assistente basta editar ou substituir os ficheiros `.txt` na pasta `docs/`:

- `faq.txt` — adicionar/editar perguntas e respostas reais
- `pacotes_politicas.txt` — atualizar preços e condições reais
- `preparacao.txt` — atualizar guias de preparação

Após editar os ficheiros, reinicia a aplicação (`Ctrl+C` e `streamlit run app.py`) para recarregar a base de conhecimento.

---

## Tecnologias utilizadas

| Tecnologia | Versão |                Função               |
| -----------|--------|-------------------------------------|
|   Python   | 3.10+  |         Linguagem principal         |
|  Streamlit | 1.35.0 |        Interface web de chat        |
|  LangChain | 0.2.1  |     Orquestração do pipeline RAG    |
| OpenAI API | 1.30.1 |   Embeddings + LLM (GPT-3.5-turbo)  |
|    FAISS   | 1.8.0  |         Base vetorial local         |
|  tiktoken  | 0.7.0  | Tokenização para contagem de tokens |

---

## Notas importantes

- A API key da OpenAI nunca é guardada — é usada apenas durante a sessão
- O FAISS corre localmente, sem necessidade de base de dados externa