"""
Uses the highest-tier model as a judge to score a response quality.
Score is 1–5. Anything below the tier threshold triggers escalation.
"""
import os
import re
from dotenv import load_dotenv
import anthropic

load_dotenv()

JUDGE_PROMPT = """You are a strict quality evaluator. Given a user prompt and a model's response,
rate the response quality from 1 to 5 where:
1 = Wrong, missing key information, or completely off-topic
2 = Partially correct but has significant gaps or errors
3 = Acceptable but mediocre — missing nuance or depth expected
4 = Good — addresses the prompt well with minor omissions
5 = Excellent — thorough, accurate, well-structured

Respond with ONLY a single integer (1, 2, 3, 4, or 5). No explanation.

User Prompt:
{prompt}

Model Response:
{response}

Your Score:"""


def judge_response(prompt: str, response: str) -> float:
    """Returns a quality score between 1.0 and 5.0."""
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    result = client.messages.create(
        model="claude-3-haiku-20240307",  # cheap model for judging, not the oracle
        max_tokens=5,
        messages=[{
            "role": "user",
            "content": JUDGE_PROMPT.format(prompt=prompt, response=response)
        }]
    )

    raw = result.content[0].text.strip()
    match = re.search(r'[1-5]', raw)
    if not match:
        return 3.0  # fallback to neutral if parsing fails
    return float(match.group())


def judge_agreement(response_a: str, response_b: str, prompt: str) -> float:
    """
    Compares two responses to the same prompt.
    Returns a similarity score from 0.0 (completely different) to 1.0 (equivalent).
    Used to detect when a cheap model diverges significantly from the oracle.
    """
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    agreement_prompt = f"""You are evaluating whether two AI responses to the same prompt convey the same key information.

Prompt: {prompt}

Response A: {response_a}

Response B: {response_b}

Rate how similar these responses are in terms of accuracy and key content from 0 to 10,
where 0 = completely different conclusions and 10 = essentially identical.
Respond with ONLY a number from 0 to 10."""

    result = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=5,
        messages=[{"role": "user", "content": agreement_prompt}]
    )

    raw = result.content[0].text.strip()
    match = re.search(r'\d+', raw)
    if not match:
        return 0.5
    score = min(10, max(0, int(match.group())))
    return score / 10.0
