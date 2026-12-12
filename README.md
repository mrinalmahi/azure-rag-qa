# azure-rag-qa

Question answering over a collection of research papers on graph neural networks and drug-target interaction. It is built as a retrieval-augmented generation (RAG) pipeline on Azure AI Search with LangChain.

## How it works

1. **Ingestion** (`ingest/`): `index.py` creates an Azure AI Search index with a 768-dimensional HNSW vector field. `fill.py` splits each PDF into 512-character chunks with 50 characters of overlap, embeds them with `intfloat/e5-base-v2`, and uploads the text, source, page and vector. `upload_docs.py` copies the raw PDFs to Azure Blob Storage.
2. **Retrieval** (`app/rag/retreivers.py`): hybrid search (vector plus keyword) on Azure AI Search, followed by a diversity cap of at most two chunks per paper and eight chunks in total. Each chunk is passed on with its paper and page number so the answer can cite it.
3. **Generation** (`app/rag/generator.py`): a LangChain prompt asks for a short answer with references. You choose between Gemini 2.5 Flash through the API or a local TinyLlama-1.1B-Chat with a LoRA adapter, which uses greedy decoding with a repetition penalty.
4. **Fine-tuning** (`finetune/`): LoRA (r=16 on the attention projections) on TinyLlama, with the base model loaded in 8-bit, trained on a small decoder-format subset of BioASQ.

## Setup

Python 3.10+ with `transformers`, `peft`, `langchain`, `langchain-community`, `langchain-huggingface`, `langchain-google-genai`, `azure-search-documents`, `azure-storage-blob`, `sentence-transformers`, `pypdf` and `python-dotenv`.

Create a `.env` file:

```
AZURE_SEARCH_SERVICE=...
AZURE_SEARCH_KEY=...
AZURE_SEARCH_INDEX=...
AZURE_BLOB_CONTAINER=...
AZURE_BLOB_CONN=...
FT_MODEL_PATH=path/to/lora/adapter
google=your-gemini-api-key
```

`FT_MODEL_PATH` and `google` both need to be set, even if you only use one of the two models.

Then run:

```
python ingest/index.py
python ingest/fill.py
cd app/rag && python rag.py
```

`rag.py` asks for a question and whether to answer with Gemini or the local model.

## Status

This is a learning project that runs locally from the command line. It has not been deployed, and there is no automated evaluation of answer quality yet.
