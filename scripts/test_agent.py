
from app.graph.workflow import agent


def main():

    print("\n====================================")
    print("     INSURANCE CUSTOMER SUPPORT")
    print("====================================")

    question = input("\nEnter your question: ")

    # Initial graph state.
    initial_state = {
        "question": question
    }

    # Execute the complete LangGraph workflow.
    result = agent.invoke(initial_state)

    # Display final answer.
    print("\n====================================")
    print("             AI RESPONSE")
    print("====================================")

    print(result["answer"])

    # Display sources used by the agent.
    print("\n====================================")
    print("             SOURCES")
    print("====================================")

    if result.get("sources"):

        for source in result["sources"]:

            print(
                f"- {source['source']} | "
                f"Page: {source['page_number']}"
            )

    else:

        print("No policy sources were required.")

    print("\n====================================")


if __name__ == "__main__":
    main()
