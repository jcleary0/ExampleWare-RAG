from langchain_community.embeddings.ollama import OllamaEmbeddings
from langchain_community.embeddings.bedrock import BedrockEmbeddings
from langchain_community.embeddings.jina import JinaEmbeddings # test this one out bc free 
from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embeddings_bedrock():
    embeddings = BedrockEmbeddings(
        credentials_profile_name='default',
        region_name='us-east-1'
    )
    return embeddings

def get_embeddings_huggingface():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
