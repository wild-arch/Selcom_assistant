import time

from knowledge import vectorestore
from ai_model import ask_model

retriever = vectorestore.as_retriever()



def the_interface():
    print("Selcom Assistant🤖: ")
    print("what's on your mind? ")

    try:

        while True:
            question = input("Type your question: ").strip()

            if question is None:
                 break
            if not question:
                 print("come again!,⌨️")
                 continue

            print("\n Thinking.....")
            start = time.time()
            response = ask_model(question, retriever)
            response_time = time.time() - start

            print("\n Assistant (responded in {response_time:.1f}s)")
            print("\n", response)

    except KeyboardInterrupt:
        print("\nThank you Bye,👋🏾!")
    except Exception as e:
        print(f"\nSomething went wrong: {e}")


if __name__ == '__main__':
    the_interface()




