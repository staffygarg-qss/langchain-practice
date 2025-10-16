"""
Example of LangChain's TransformChain

TransformChain allows you to create a custom transformation step in a chain
that doesn't involve calling an LLM, useful for data preprocessing or formatting.
"""

from langchain.chains import TransformChain, LLMChain, SequentialChain
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate


# Define a transformation function
def transform_func(inputs: dict) -> dict:
    """
    Custom transformation function that processes input text.
    This could be any preprocessing step like cleaning, formatting, etc.
    """
    text = inputs["text"]

    # Example transformations
    transformed_text = text.strip().upper()
    word_count = len(text.split())

    return {
        "transformed_text": transformed_text,
        "word_count": word_count,
        "original_text": text
    }


# Create a TransformChain
transform_chain = TransformChain(
    input_variables=["text"],
    output_variables=["transformed_text", "word_count", "original_text"],
    transform=transform_func
)


# Example 1: Using TransformChain standalone
def example_standalone():
    print("=== Example 1: Standalone TransformChain ===\n")

    result = transform_chain.invoke({"text": "  hello world from langchain  "})

    print(f"Original: {result['original_text']}")
    print(f"Transformed: {result['transformed_text']}")
    print(f"Word Count: {result['word_count']}\n")


# Example 2: Combining TransformChain with LLMChain
def example_with_llm():
    print("=== Example 2: TransformChain + LLMChain ===\n")

    # Define a more complex transformation
    def preprocess_input(inputs: dict) -> dict:
        text = inputs["raw_input"]
        # Extract numbers and clean text
        words = text.split()
        numbers = [w for w in words if w.isdigit()]
        clean_text = " ".join([w for w in words if not w.isdigit()])

        return {
            "clean_text": clean_text,
            "extracted_numbers": ", ".join(numbers) if numbers else "none"
        }

    # Create preprocessing chain
    preprocess_chain = TransformChain(
        input_variables=["raw_input"],
        output_variables=["clean_text", "extracted_numbers"],
        transform=preprocess_input
    )

    # Create LLM chain
    llm = ChatOpenAI(temperature=0.7)
    prompt = PromptTemplate(
        input_variables=["clean_text", "extracted_numbers"],
        template="""
        Text: {clean_text}
        Numbers found: {extracted_numbers}

        Please create a summary of the text and mention if any numbers were found.
        """
    )

    llm_chain = LLMChain(llm=llm, prompt=prompt, output_key="summary")

    # Combine chains
    sequential_chain = SequentialChain(
        chains=[preprocess_chain, llm_chain],
        input_variables=["raw_input"],
        output_variables=["clean_text", "extracted_numbers", "summary"],
        verbose=True
    )

    # Run the combined chain
    result = sequential_chain.invoke({
        "raw_input": "I bought 3 apples and 5 oranges from the store 123"
    })

    print(f"Clean Text: {result['clean_text']}")
    print(f"Extracted Numbers: {result['extracted_numbers']}")
    print(f"Summary: {result['summary']}\n")


# Example 3: Data normalization with TransformChain
def example_data_normalization():
    print("=== Example 3: Data Normalization ===\n")

    def normalize_data(inputs: dict) -> dict:
        """Normalize and structure data"""
        raw_data = inputs["raw_data"]

        # Parse structured data
        lines = raw_data.strip().split("\n")
        parsed_data = {}

        for line in lines:
            if ":" in line:
                key, value = line.split(":", 1)
                parsed_data[key.strip().lower().replace(" ", "_")] = value.strip()

        return {
            "normalized_data": str(parsed_data),
            "field_count": len(parsed_data)
        }

    normalize_chain = TransformChain(
        input_variables=["raw_data"],
        output_variables=["normalized_data", "field_count"],
        transform=normalize_data
    )

    raw_data = """
    Name: John Doe
    Age: 30
    City: New York
    Occupation: Software Engineer
    """

    result = normalize_chain.invoke({"raw_data": raw_data})

    print(f"Normalized Data: {result['normalized_data']}")
    print(f"Field Count: {result['field_count']}\n")


if __name__ == "__main__":
    # Run standalone example
    example_standalone()

    # Run data normalization example
    example_data_normalization()

    # Uncomment to run LLM example (requires OpenAI API key)
    # example_with_llm()
