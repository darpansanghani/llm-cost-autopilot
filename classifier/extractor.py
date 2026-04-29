import re
from dataclasses import dataclass


COMPLEXITY_SIGNAL_WORDS = {
    "tier3": [
        "analyze", "critique", "design", "architect", "evaluate", "debate",
        "compare and contrast", "argue", "justify", "create a strategy",
        "what would happen if", "synthesize", "step by step", "reason through",
    ],
    "tier2": [
        "summarize", "classify", "identify", "explain", "describe", "outline",
        "list the", "what are the", "how does", "pros and cons",
    ],
    "tier1": [
        "extract", "reformat", "translate", "convert", "fix the grammar",
        "spell check", "what is", "when was", "who is", "list all emails",
    ],
}


@dataclass
class PromptFeatures:
    token_count: int
    word_count: int
    sentence_count: int
    has_code_block: bool
    has_numbered_steps: bool
    num_constraints: int        # count of phrases like "must", "should", "ensure"
    context_provided: bool      # does the prompt include a large block of pasted context?
    output_format_complexity: int  # 0 = any, 1 = structured (list/table), 2 = code/JSON
    tier3_signal_count: int
    tier2_signal_count: int
    tier1_signal_count: int
    question_count: int
    instruction_verb_count: int


def extract_features(prompt: str) -> PromptFeatures:
    prompt_lower = prompt.lower()
    words = prompt.split()
    sentences = re.split(r'[.!?]+', prompt)

    tier3_hits = sum(1 for w in COMPLEXITY_SIGNAL_WORDS["tier3"] if w in prompt_lower)
    tier2_hits = sum(1 for w in COMPLEXITY_SIGNAL_WORDS["tier2"] if w in prompt_lower)
    tier1_hits = sum(1 for w in COMPLEXITY_SIGNAL_WORDS["tier1"] if w in prompt_lower)

    constraint_words = ["must", "should", "ensure", "only", "exactly", "no more than", "at least"]
    num_constraints = sum(prompt_lower.count(cw) for cw in constraint_words)

    has_code = "```" in prompt or prompt.count("    ") > 3
    has_steps = bool(re.search(r'^\s*\d+[\.\)]\s', prompt, re.MULTILINE))

    # Simple heuristic: if more than 30% of the prompt is in one block, it's provided context
    context_provided = len(max(prompt.split("\n\n"), key=len, default="")) > len(prompt) * 0.3

    output_format_complexity = 0
    if any(kw in prompt_lower for kw in ["json", "yaml", "table", "markdown"]):
        output_format_complexity = 2
    elif any(kw in prompt_lower for kw in ["list", "bullet", "numbered"]):
        output_format_complexity = 1

    question_count = prompt.count("?")
    instruction_verbs = ["write", "generate", "create", "build", "implement", "make", "produce"]
    instruction_verb_count = sum(1 for v in instruction_verbs if v in prompt_lower)

    return PromptFeatures(
        token_count=len(words) * 4 // 3,   # rough approximation
        word_count=len(words),
        sentence_count=len([s for s in sentences if s.strip()]),
        has_code_block=has_code,
        has_numbered_steps=has_steps,
        num_constraints=num_constraints,
        context_provided=context_provided,
        output_format_complexity=output_format_complexity,
        tier3_signal_count=tier3_hits,
        tier2_signal_count=tier2_hits,
        tier1_signal_count=tier1_hits,
        question_count=question_count,
        instruction_verb_count=instruction_verb_count,
    )


def features_to_vector(f: PromptFeatures) -> list[float]:
    return [
        f.token_count,
        f.word_count,
        f.sentence_count,
        int(f.has_code_block),
        int(f.has_numbered_steps),
        f.num_constraints,
        int(f.context_provided),
        f.output_format_complexity,
        f.tier3_signal_count,
        f.tier2_signal_count,
        f.tier1_signal_count,
        f.question_count,
        f.instruction_verb_count,
    ]
