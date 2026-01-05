from openai import OpenAI
import time

# Initialize OpenAI client
client = OpenAI(
    api_key="xxx",
    base_url="xxx"
)


def generate_echo_source(text):
    """
    Use LLM API to generate echo source for the text (following specified prompt and format)
    """
    # Construct prompt
    prompt = f"""As an expert in linguistics and social cognition, please complete the following tasks based on the given text: first, analyze the core theme of the text; then, centering on this theme, analyze the socially prevalent views related to it, the conventional expectations in specific scenarios, or the widely recognized common values, so as to identify the "echo source" of the text. Your response must follow the fixed structure " People usually believe that XXX " and be concise and accurate.
Examples:
Text 1: Double standards are an interesting phenomenon.
Answer 1: People usually believe that ethical and evaluative standards should be applied consistently and universally to all parties in a given situation, and that a failure to do so constitutes hypocrisy or unfairness.
Text 2: Staying at school for 12 consecutive hours is so exciting!
Answer 2: People usually believe that spending extended continuous hours (such as 12 hours) in a school environment is typically associated with fatigue, pressure, or obligation rather than excitement.

Given text: {text}"""

    try:
        completion = client.chat.completions.create(
            model="xxx",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,  # Shorten tokens to ensure concise output
            temperature=0.1,
            timeout=30  # Set timeout
        )
        # Extract and clean output content
        echo_source = completion.choices[0].message.content.strip()
        # Ensure output follows specified format (error-tolerant processing)
        if not echo_source.startswith("People usually believe that"):
            # If model output format is incorrect, extract core content and reconstruct
            echo_source = f"People usually believe that {echo_source}"
        return echo_source
    except Exception as e:
        print(f"Error generating echo source: {e}")
        # Return default placeholder in case of error to avoid interrupting the process
        return "People usually believe that unknown"


def process_txt_file(input_file, output_file):
    """
    Process original txt file, generate echo source text and write to new file
    :param input_file: Path to original txt file
    :param output_file: Path to output echo source txt file
    """
    # Read original file content
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Process each line of text to generate echo source
    results = []
    for idx, line in enumerate(lines, 1):
        # Skip empty lines
        if not line.strip():
            continue

        # Split text and label (split by last ., handling cases where text contains .)
        text_part = line.rsplit('.', 1)[0].strip()
        # Label part not needed, only extract text

        print(f"Processing line {idx}: {text_part[:50]}...")

        # Call API to generate echo source (add delay to avoid too fast requests)
        time.sleep(1)
        echo_source = generate_echo_source(text_part)

        # Construct output line: number id.echo source text
        output_line = f"{idx}.{echo_source}"
        results.append(output_line)

    # Write results to new file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(results))

    print(f"\nProcessing completed! Echo source text written to: {output_file}")
    print(f"Total {len(results)} lines processed")


# Main program execution
if __name__ == "__main__":
    # Replace with your original txt file path and output file path
    INPUT_FILE = ""  # Original text file
    OUTPUT_FILE = ""  # Generated echo source file

    process_txt_file(INPUT_FILE, OUTPUT_FILE)