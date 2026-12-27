
from langgraph.graph import StateGraph, START, END

from app.graph.state import AgentState

from app.graph.nodes import (
    classify_intent,
    retrieve_policy,
    generate_answer,
    direct_response
)


# ---------------------------------------------------------
# 1. ROUTING FUNCTION
# ---------------------------------------------------------

def route_after_classification(state):

    intent = state["intent"]

    if intent == "policy_question":
        return "retrieve_policy"

    return "direct_response"


# ---------------------------------------------------------
# 2. BUILD THE LANGGRAPH WORKFLOW
# ---------------------------------------------------------

def build_agent():

    # Create graph using our shared state schema.
    graph_builder = StateGraph(AgentState)

    # Register nodes.
    graph_builder.add_node(
        "classify_intent",
        classify_intent
    )

    graph_builder.add_node(
        "retrieve_policy",
        retrieve_policy
    )

    graph_builder.add_node(
        "generate_answer",
        generate_answer
    )

    graph_builder.add_node(
        "direct_response",
        direct_response
    )

    # Entry point.
    graph_builder.add_edge(
        START,
        "classify_intent"
    )

    # Conditional routing after classification.
    graph_builder.add_conditional_edges(
        "classify_intent",
        route_after_classification,
        {
            "retrieve_policy": "retrieve_policy",
            "direct_response": "direct_response"
        }
    )

    # Policy retrieval -> Answer generation.
    graph_builder.add_edge(
        "retrieve_policy",
        "generate_answer"
    )

    # Both response paths terminate the graph.
    graph_builder.add_edge(
        "generate_answer",
        END
    )

    graph_builder.add_edge(
        "direct_response",
        END
    )

    # Compile the graph.
    return graph_builder.compile()


# ---------------------------------------------------------
# 3. CREATE AGENT INSTANCE
# ---------------------------------------------------------

agent = build_agent()
