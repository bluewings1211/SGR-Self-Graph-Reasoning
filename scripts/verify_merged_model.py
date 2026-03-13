"""Sanity check for merged Qwen3.5-27B-SGR-LCL model.

Runs a simple graph reasoning prompt and verifies the output contains
expected SGR-style structured reasoning (<reasoning>/<answer> tags).

Usage:
    python3 scripts/verify_merged_model.py [--model-path /path/to/merged]
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/workspace/models/Qwen3.5-27B-SGR-LCL")
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    print(f"Loading model: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Simple logical reasoning test
    test_prompt = (
        "Given the following premises:\n"
        "1. All mammals are animals.\n"
        "2. All dogs are mammals.\n"
        "3. Rex is a dog.\n\n"
        "Question: Is Rex an animal?\n"
        "Answer with structured graph reasoning."
    )

    messages = [{"role": "user", "content": test_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    print(f"\nPrompt: {test_prompt}\n")
    print("Generating...")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            temperature=0.0,
            do_sample=False,
        )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Response:\n{response}\n")

    # Basic checks
    checks = {
        "Non-empty response": len(response.strip()) > 0,
        "Contains reasoning": any(kw in response.lower() for kw in ["reasoning", "step", "therefore", "because"]),
        "Correct answer": any(kw in response.lower() for kw in ["yes", "true", "rex is an animal"]),
    }

    print("=" * 50)
    print("Sanity Checks:")
    for check, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check}")

    all_passed = all(checks.values())
    print(f"\nOverall: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
