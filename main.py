import os
from dotenv import load_dotenv
import asyncio
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI
from llama_index.multi_modal_llms.openai import OpenAIMultiModal
# from llama_index.core.multi_modal_llms.generic_utils import load_image_urls 
from llama_index.core import VectorStoreIndex,SimpleDirectoryReader
from llama_index.core import Settings,StorageContext, load_index_from_storage
from llama_index.embeddings.openai import OpenAIEmbedding
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")




Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large", api_key=api_key)


PERSIST_DIR = "./storage"

# Check if storage already exists
if os.path.exists(PERSIST_DIR) and len(os.listdir(PERSIST_DIR)) > 0:
    print("📂 Loading existing index from storage...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)
else:
    print("🆕 No index found, creating a new one...")
    documents = SimpleDirectoryReader('data').load_data()
    index = VectorStoreIndex.from_documents(documents, embed_model=Settings.embed_model)
    index.storage_context.persist(persist_dir=PERSIST_DIR)

# Create query engine
query_engine = index.as_query_engine()
image_documents = SimpleDirectoryReader('imgdf').load_data()
openai_mm_llm = OpenAIMultiModal(
    model="gpt-4-vision-preview", api_key=api_key, max_new_tokens=300
)


def multiply(a: float, b: float) -> float:
    """Useful for multiplying two numbers."""
    return a * b

async def search_documents(query: str) -> str:
    """  Useful for answering natural language questions about an personal essay written by Paul Graham. """
    response = query_engine.query(query)
    return str(response)



agent = FunctionAgent(
    tools=[multiply,search_documents],   
    llm=OpenAI(api_key=api_key, temperature=0  ,model="gpt-4o-mini"),
    # verbose=True,
    system_prompt="""You are a helpful assistant that can perform calculations
    and search through documents to answer questions.""",

)

ctx = Context(agent)

async def main():
    # response = await agent.run("What is 12.5 multiplied by 3.4?")
    # response = await agent.run("My name is Subhadeep Paul", ctx=ctx)
    # response = await agent.run("What is my name?", ctx=ctx)
    response = await agent.run(
        "What does Paul Graham say about the future of AI in his essay?"
    )
    # response =  openai_mm_llm.complete(
    # prompt="what is in the image?", image_documents=image_documents
    # )
    print(str(response))


if __name__ == "__main__":
    asyncio.run(main())    
