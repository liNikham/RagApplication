# Graph Workflow - to be implemented
from langgraph.graph import StateGraph, END
from app.graph.state import GraphState
from app.graph.nodes import (
    retrieve_node,
    grade_documents_node,
    generate_answer_node
)

# 1. Initialize the StateGraph with our shared GraphState schema
workflow = StateGraph(GraphState)

# 2. Register all nodes to the graph
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade_documents", grade_documents_node)
workflow.add_node("generate_answer", generate_answer_node)

# 3. Define the connections (Edges)
# Set the entry point of the graph
workflow.set_entry_point("retrieve")

# Add linear transitions between the steps
workflow.add_edge("retrieve", "grade_documents")
workflow.add_edge("grade_documents", "generate_answer")

# Once the answer is generated, the workflow terminates
workflow.add_edge("generate_answer", END)

# 4. Compile the graph into a runnable application
graph = workflow.compile()
