from get_embedding import get_embeddings_huggingface
from langchain_community.vectorstores.chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def query_rag(query_text: str):
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embeddings_huggingface()
    )

    # ✅ returns (Document, score)
    results = db.similarity_search_with_score(query_text, k=5)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).format(
        context=context_text,
        question=query_text
    )
    print(prompt)

    model = Ollama(model="llama3.2:3b")
    response_text = model.invoke(prompt)


    sources = [doc.metadata.get("id") for doc, _score in results]
    print(f"Response: {response_text}\nSources: {sources}")
    return response_text

if __name__ == "__main__":
    query_rag("What is the general sentiment for ExampleWare?")
