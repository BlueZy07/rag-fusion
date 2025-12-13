from typing import TypedDict, List, Dict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from operator import add
from .chroma import SmartRetriever
from .const import OPENAI_API_KEY


# initialize the vector DB and retriever
retriever = SmartRetriever()


# define state for the worflow.
class RagFusionState(TypedDict):
  original_query: str # query we got from the user!
  generated_queries: List[str] # relevant sub quries which llm generated.
  retrieval_results: Annotated[List[List[str]], add] # retrieved docs for each query
  final_docs: List[str] # final docs after fusion [RRF applied]


# initialize the LLM
llm = ChatOpenAI(
  api_key=OPENAI_API_KEY, 
  model_name="gpt-4.1-nano-2025-04-14", 
  temperature=0.5
)

## ---------------------- DEFINE THE NODES ---------------------- ##

def generate_queries_node(state: RagFusionState) -> Dict[str | List[str]]:
  user_input: str = state["original_query"]
  system_message = SystemMessage(
    content="""You are a helpful assistant that generates multiple search queries based on a single input query.
    Your task is to generate 4 different search queries that are relevant to the user's original query.
    These queries will be used to retrieve documents from a vector database.
    The goal is to cover different aspects of the user's intent to improve retrieval accuracy.
      OUTPUT FORMAT:
      - You must output exactly 4 queries.
      - Each query must be on a new line.
      - Do not number the queries.
      - Do not add any introductory or concluding text.
      - Just the 4 queries, separated by newlines.
    """
  )
  human_message = HumanMessage(content=user_input)
  # invoke the LLM
  response = llm.invoke([system_message, human_message])
  queries: List[str] = [line.strip() for line in response.content.split("\n") if line.strip()]
  #
  return {
    "generated_queries": queries
  }


def retrieval_node(
  state: RagFusionState,
) -> Dict[str, List[List[str]]]:
  queries: List[str] = state["generated_queries"]
  all_results = []
  #
  for query in queries:
    search_response = retriever.search(query)
    documents: List[str] = []
    for _document in search_response:
      documents.append(_document.page_content)
    #
    all_results.append(documents)
  #
  return {
    "retrieval_results": all_results
  }


def fusion_node(state: RagFusionState):
  results_lists = state["retrieval_results"]
  # RRF Constant (usually 60)
  k = 60
  # Dictionary to store scores: { "document_content_string": score }
  doc_scores = {}
  # Dictionary to keep the actual doc object: { "document_content_string": DocumentObject }
  doc_map = {}
  #
  # Iterate through each query's results
  for doc_list in results_lists:
    # Iterate through the documents in that list with their rank (index)
    for rank, doc in enumerate(doc_list):
      content = doc.page_content
      # save the doc object so we can recover it later
      if content not in doc_map:
        doc_map[content] = doc
        doc_scores[content] = 0
      # --- RRF MATH HAPPENS HERE ---
      # Formula: 1 / (k + rank)
      # Rank 0 (1st place) gets 1/60
      # Rank 1 (2nd place) gets 1/61 (smaller score)
      doc_scores[content] += 1 / (k + rank)
  #
  # Sort documents by score (Highest score first)
  sorted_content = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
  # Reconstruct the list of Document objects
  final_sorted_docs = [doc_map[content] for content in sorted_content]
  #
  return {"final_docs": final_sorted_docs}

# TODO: Next we need to implement the Generation Node for final answer generation.

# Build the Graph
workflow = StateGraph(RagFusionState)

# Add the node
workflow.add_node("generate_queries", generate_queries_node)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("rank_fusion", fusion_node)

# Add the edges (The flow execution)
workflow.add_edge(START, "generate_queries")
workflow.add_edge("generate_queries", "retrieval")
workflow.add_edge("retrieval", "rank_fusion")
workflow.add_edge("rank_fusion", END)

# Compile the graph
app = workflow.compile()

# Invoke the Graph
initial_input = {"original_query": "What is colombo city? I need bit more details about it."}
result = app.invoke(initial_input)

# Output Results
print(f"Original: {result['original_query']}")
print("-" * 20)
print("Generated Queries:")
for q in result['generated_queries']:
    print(f"- {q}")
