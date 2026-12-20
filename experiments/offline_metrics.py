from vllm import LLM, SamplingParams

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def main():
    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False, #For eval time so that we can reroduce and not get diff time due to this further on
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
    )

    tokenizer = llm.get_tokenizer()

    questions = [
        "What is KV caching?",
        "Explain self-attention in simple terms.",
        "Why is GPU memory important for LLM inference?",
    ]

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for question in questions
    ]

    outputs = llm.generate(
        prompts,
        sampling_params,
    )

    for question, output in zip(questions, outputs):
        completion = output.outputs[0]

        print("=" * 60)
        print("Question:", question)
        print("Response:", completion.text)
        print("Input tokens:", len(output.prompt_token_ids))
        print("Output tokens:", len(completion.token_ids))
        print("Finish reason:", completion.finish_reason)


if __name__ == "__main__":
    main()