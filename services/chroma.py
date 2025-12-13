from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from .const import OPENAI_API_KEY

class VectorDB:
  def __init__(
      self,
      embedding_model: str = "text-embedding-3-small",
  ):
    print("Initializing the Embedding model and Chroma vector DB .... ")

    # initialize the embedding model
    self.embedding = OpenAIEmbeddings(
      api_key=OPENAI_API_KEY,
      model_name=embedding_model
    )

    # make in-memory chroma instance
    self.chroma = Chroma.from_documents(
      documents=self.__get_documents_chunks(),
      embedding=self.embedding,
      collection_name="rag_fusion_collection"
    )

    # make the retriever
    self.retriever = self.chroma.as_retriever(
      search_type="similarity",
      search_kwargs={"k": 2} # top 2 relevant docs
    )

    print("Chroma Vector DB initialized successfully ... !!")

  @staticmethod
  def __get_documents_chunks() -> list[str]:
    # todo: for now we will add dummy data ...
    docs = [
      Document(page_content="Colombo is the commercial capital and largest city of Sri Lanka by population."),
      Document(page_content="The Pettah Market is an open market in the suburb of Pettah in the city of Colombo."),
      Document(page_content="Colombo has a tropical rainforest climate, falling just short of a tropical monsoon climate."),
      Document(page_content="The Lotus Tower is a prominent landmark in Colombo, standing 350 meters tall."),
      Document(page_content="Galle Face Green is a promenade stretching for half a kilometre along the coast in the heart of Colombo."),
      Document(page_content="The National Museum of Colombo contains a collection of regalia of the country, including the throne and crown of the Kandyan monarchs."),
      Document(page_content="Kandy is a major city in Sri Lanka located in the Central Province (Not Colombo)."),
    ]
    return docs

  def get_retriever(self) -> Chroma:
    return self.retriever
