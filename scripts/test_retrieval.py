
from app.retrieval.retriever import search_policy


def main():

    print("\nCUSTOMER SUPPORT - POLICY SEARCH")

    while True:

        query = input(
            "\nEnter customer question (type exit to stop): "
        )

        if query.lower().strip() == "exit":
            break

        try:

            results = search_policy(
                query=query,
                k=4
            )

            print("\nRETRIEVED POLICY INFORMATION")

            for i, result in enumerate(results, start=1):

                print("\n" + "=" * 60)

                print(f"Result: {i}")

                print(f"Source: {result['source']}")

                print(f"Page: {result['page_number']}")

                print(f"Distance: {result['distance']:.4f}")

                print("\nContent:")

                print(result["content"])

                print("=" * 60)

        except Exception as error:

            print(f"Search failed: {error}")


if __name__ == "__main__":

    main()
