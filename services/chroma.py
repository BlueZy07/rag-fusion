import os
import json

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from pydantic import BaseModel, Field
from typing import Literal, Optional
from .const import OPENAI_API_KEY


VALID_SOURCES = Literal["traditional_food", "traditional_place", "traditional_dance", "morden_food", "morden_place"]
VALID_CATEGORIES = Literal["food", "place", "people", "animal"]
VALID_COUNTRIES = Literal["sri_lanka", "australia", "japan"]

class SearchMetadata(BaseModel):
  """
    Extracts metadata filters from a user query for vector database search.
    Only extract if clearly mentioned or implied.
  """
  source: Optional[VALID_SOURCES] = Field(
    default=None,
    description="Source of the document, one of [traditional_food, traditional_place, traditional_dance, morden_food, morden_place]"
  )
  category: Optional[VALID_CATEGORIES] = Field(
    default=None,
    description="Category of the document, one of [food, place, people, animal]"
  )
  country: Optional[VALID_COUNTRIES] = Field(
    default=None,
    description="Country related to the document, one of [sri_lanka, australia, japan]"
  )


class SmartRetriever:
  def __init__(
      self,
      embedding_model: str = "text-embedding-3-small",
      llm_model: str = "gpt-4.1-nano-2025-04-14",
  ):
    print("Initializing the Embedding model and Chroma vector DB .... ")

    # initialize the embedding model
    self.embedding = OpenAIEmbeddings(
      api_key=OPENAI_API_KEY,
      model=embedding_model
    )

    # make in-memory chroma vector DB
    self.chroma = Chroma.from_documents(
      documents=self.__get_documents_chunks(),
      embedding=self.embedding,
      collection_name="rag_fusion_collection"
    )
    # Initialize the LLM for metadata extraction
    self.llm = ChatOpenAI(
      api_key=OPENAI_API_KEY,
      model=llm_model,
      temperature=0.0
    ).bind(
        system="""You are an expert metadata extractor. Given a user query, 
        you need to extract relevant metadata fields to filter vector database searches.
        The possible metadata fields are:
          - source: one of [traditional_food, traditional_place, traditional_dance, morden_food, morden_place]
          - category: one of [food, place, people, animal]
          - country: one of [sri_lanka, australia, japan]
        Only extract a field if it is explicitly mentioned or can be clearly inferred from the query.
        If the query does not explicitly or implicitly mention any of these fields, 
        return None for that field.
        OUTPUT FORMAT:
        Return the output in JSON format with keys source, category, and country.
        If a field is not mentioned, set its value to null.
        Example Output:
        {
          "source": "traditional_food",
          "category": null,
          "country": "sri_lanka"
        }
        """
    )
    self.query_metadata_analyzer = self.llm.with_structured_output(SearchMetadata)
    #
    print("Chroma Vector DB initialized successfully ... !!")

  @staticmethod
  def __get_documents_chunks() -> list[str]:
    # read the data from the json file in ../data/srilankan_cities.json
    raw_data = []
    with open(os.path.join("data", "data.json"), "r") as f:
      raw_data = json.load(f)
    #
    docs = []
    for item in raw_data:
      # Create the Document object with content and metadata
      doc = Document(
        page_content=item["text"],
        metadata={**item["meta"], "id": item["id"]}  # Add ID to metadata, later used for retrieval
      )
      docs.append(doc)
    #
    return docs

  def search(self, query: str) -> list[Document]:
    """
      Given a user query, extract metadata filters using the LLM.
      Then perform a vector DB search with those filters.
      Return the search results.
    """
    response = self.query_metadata_analyzer.invoke(query)
    metadata = response.model_dump()
    #
    filters = [
      {k: {"$eq": v}} for k, v in metadata.items() 
      if v is not None
    ]
    
    chroma_filter = None
    if len(filters) == 1:
      chroma_filter = filters[0]
    elif len(filters) > 1:
      chroma_filter = {"$and": filters}
    #
    results = self.chroma.similarity_search(
      query=query, 
      k=2, 
      filter=chroma_filter if chroma_filter else None
    )
    #
    return results
