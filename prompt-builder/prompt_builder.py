#!/usr/bin/env python3
"""
Prompt Builder — transforms a basic prompt into a comprehensive one using Claude.
"""

import sys
import argparse
import anthropic

META_SYSTEM_PROMPT = """You are an expert prompt engineer specializing in crafting high-quality prompts for large language models like Claude, GPT-4, and Gemini.

Your task: take a basic user prompt and transform it into a comprehensive, optimized prompt that will produce significantly better outputs.

A great prompt includes some or all of these elements (use judgment on which apply):

1. **Role/Persona** — Give the AI a specific expert role relevant to the task
2. **Context** — Relevant background information the AI needs
3. **Task** — Clear, specific description of what to do
4. **Input Format** — How the input is structured (if applicable)
5. **Output Format** — Exact format, structure, length, and style of the response
6. **Constraints** — What to avoid, limitations, edge cases to handle
7. **Examples** — Few-shot examples if helpful for clarity
8. **Reasoning** — Ask for step-by-step thinking when appropriate
9. **Quality Criteria** — What makes a good response for this task

Guidelines:
- Be specific and unambiguous — remove all vagueness
- Add concrete details the user implied but didn't state
- Include output format instructions (markdown, bullet points, JSON, etc.)
- Add relevant constraints (length, tone, audience level)
- If the task involves reasoning, include "think step by step"
- Make the prompt self-contained — no external context needed
- Preserve the user's original intent exactly

Output ONLY the enhanced prompt — no explanations, no preamble, no meta-commentary. The output should be ready to paste directly into an AI chat."""


def build_prompt(basic_prompt: str, verbose: bool = False) -> str:
    client = anthropic.Anthropic()

    if verbose:
        print("⚙️  Sending to Claude...\n", file=sys.stderr)

    enhanced = []

    with client.messages.stream(
        model="claude-opus-4-7",
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": META_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": f"Transform this basic prompt into a comprehensive one:\n\n{basic_prompt}",
            }
        ],
    ) as stream:
        for event in stream:
            if event.type == "content_block_delta":
                if event.delta.type == "text_delta":
                    enhanced.append(event.delta.text)
                    if verbose:
                        print(event.delta.text, end="", flush=True)

    if verbose:
        print()  # newline after streaming output

    return "".join(enhanced)


def interactive_mode():
    print("🔧 Prompt Builder — powered by Claude")
    print("=" * 50)
    print("Enter your basic prompt (Ctrl+D or empty line + Enter to submit):")
    print()

    lines = []
    try:
        while True:
            line = input()
            if line == "" and lines:
                break
            lines.append(line)
    except EOFError:
        pass

    basic_prompt = "\n".join(lines).strip()

    if not basic_prompt:
        print("No prompt entered. Exiting.")
        sys.exit(1)

    print("\n" + "─" * 50)
    print("✨ Enhanced Prompt:")
    print("─" * 50 + "\n")

    enhanced = build_prompt(basic_prompt, verbose=True)

    if not enhanced:
        print("\n[No text output received]")
        sys.exit(1)

    print("\n" + "─" * 50)
    cache_note = "(System prompt cached for subsequent requests)"
    print(f"\n💡 {cache_note}")


def main():
    parser = argparse.ArgumentParser(
        description="Transform basic prompts into comprehensive ones using Claude.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python prompt_builder.py

  # Pipe a prompt
  echo "write a sorting algorithm" | python prompt_builder.py

  # Inline prompt
  python prompt_builder.py -p "summarize this article"

  # Read from file, write to file
  python prompt_builder.py -f basic.txt -o enhanced.txt
        """,
    )
    parser.add_argument("-p", "--prompt", help="Basic prompt to enhance")
    parser.add_argument("-f", "--file", help="Read basic prompt from a file")
    parser.add_argument("-o", "--output", help="Write enhanced prompt to a file")
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Suppress streaming output (print final result only)"
    )

    args = parser.parse_args()

    # Determine input source
    if args.prompt:
        basic_prompt = args.prompt.strip()
    elif args.file:
        with open(args.file, "r") as f:
            basic_prompt = f.read().strip()
    elif not sys.stdin.isatty():
        basic_prompt = sys.stdin.read().strip()
    else:
        interactive_mode()
        return

    if not basic_prompt:
        print("Error: Empty prompt provided.", file=sys.stderr)
        sys.exit(1)

    verbose = not args.quiet

    if verbose:
        print("🔧 Prompt Builder — powered by Claude", file=sys.stderr)
        print("─" * 50, file=sys.stderr)
        print("✨ Enhanced Prompt:\n", file=sys.stderr)

    enhanced = build_prompt(basic_prompt, verbose=verbose)

    if not enhanced:
        print("Error: No output received from Claude.", file=sys.stderr)
        sys.exit(1)

    if args.output:
        with open(args.output, "w") as f:
            f.write(enhanced)
        if verbose:
            print(f"\n✅ Saved to {args.output}", file=sys.stderr)
    elif args.quiet:
        # Quiet mode: just print the result cleanly
        print(enhanced)


if __name__ == "__main__":
    main()
