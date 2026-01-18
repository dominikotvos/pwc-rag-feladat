# Agentic RAG Chatbot

An Agentic RAG chatbot built with LangGraph that demonstrates autonomous
decision-making, query decomposition, and self-correction capabilities.

## Architecture

```
                                    ┌─────────────┐
                                    │  Decomposer │
                                    │ (complex Q) │
                                    └──────┬──────┘
                                           │
User Query → Router ───────────────────────┼────► Retriever → Grader → Synthesizer
               │                           │          ↑          │
               │ (off-topic)               │          └──────────┘
               └───────────────────────────┴────► Synthesizer (re-retrieve if < 0.6)
                                          (direct)
```

### Pipeline Components

| Component   | Role                                 | Technology                |
|-------------|--------------------------------------|---------------------------|
| Router      | Classifies query type                | LLM-based classification  |
| Decomposer  | Splits complex questions             | LLM prompt                |
| Retriever   | Fetches docs from vector store       | ChromaDB similarity search|
| Grader      | Scores document relevance (0-1)      | LLM evaluation            |
| Synthesizer | Generates answer with citations      | LLM with retrieved context|

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your API key to .env
jupyter notebook agentic_rag_chatbot.ipynb
```

## LLM Providers

The system supports three LLM backends. Set `LLM_PROVIDER` in `.env`:

| Provider              | Cost                | Setup                          |
|-----------------------|---------------------|--------------------------------|
| **Groq** (default)    | Free tier available | Get key at console.groq.com    |
| **Ollama**            | Free (local)        | Run `ollama pull llama3.2`     |
| **HuggingFace**       | Free tier available | Get token at huggingface.co    |

I went with Groq as the default because it has a generous free tier and the
inference is fast enough for interactive use. Ollama is a good option if you
want to run everything locally without API calls.

## Design Decisions

### Vector Store: ChromaDB

I chose ChromaDB because it's simple to set up with no external server needed,
works well for prototypes and small-to-medium datasets, and persists to disk
so you don't have to re-embed on every run.

For production with larger datasets, I'd probably switch to Pinecone or
Weaviate.

### Embedding Model: all-MiniLM-L6-v2

This is a lightweight sentence-transformer model that runs fine on CPU. The
embeddings are good enough for this demo. For better retrieval quality, you
could swap in a larger model like `bge-large` or use OpenAI's embeddings
(but that costs money).

### Chunking Strategy

I'm using `RecursiveCharacterTextSplitter` with a chunk size of 800 characters
and an overlap of 200 characters. The chunk size is large enough to keep some
context but small enough for precise retrieval, and the overlap helps when
relevant info spans chunk boundaries. I tried a few different values and these
seemed to work best for Wikipedia content.

### Relevance Threshold: 0.6

The grader scores retrieved documents from 0 to 1. If the score is below 0.6,
the system retries with more documents. This threshold is somewhat arbitrary,
in practice you'd tune it based on how often the system gives bad answers vs.
how many retries you're willing to tolerate.

### Query Decomposition

For complex questions like "Compare X and Y", the router sends them to the
decomposer first. This breaks the question into sub-questions that can each
be answered with focused retrieval. The idea is that "What is X?" and
"What is Y?" will each retrieve more relevant documents than the combined
question.

## Agentic Behaviors

1. **Routing**: The agent decides how to handle each query rather than
   following a fixed path
2. **Decomposition**: Complex questions get broken into manageable sub-tasks
3. **Self-correction**: Low relevance scores trigger automatic re-retrieval
4. **Quality gating**: The grader prevents bad context from reaching the
   synthesizer

## Known Limitations

- **No conversation memory**: Each query is independent, the agent doesn't
  remember previous turns.
- **Single knowledge domain**: Only knows about AI/ML topics from the
  Wikipedia articles we loaded.
- **English only**: The embedding model and prompts assume English input.
- **No streaming**: Responses come all at once, which feels slow for longer
  answers.
- **LLM-dependent grading**: The relevance score depends on the LLM's
  judgment, which isn't always consistent.

## File Structure

```
.
├── agentic_rag_chatbot.ipynb  # Main notebook with all code
├── requirements.txt           # Python dependencies
├── .env.example               # Template for environment variables
├── .gitignore                 # Git ignore rules
├── chroma_db/                 # Vector store (generated on first run)
└── README.md                  # This file
```
