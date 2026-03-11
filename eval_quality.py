"""
Response Quality Evaluator — LLM-as-Judge ($0 with local Ollama)
Evaluates chatbot responses before sending to users.
"""
import httpx
import json
import re
from typing import Optional
from dataclasses import dataclass

OLLAMA_URL = "http://localhost:11434"
EVAL_MODEL = "qwen3.5:35b-a3b"


@dataclass
class EvalResult:
    score: int          # 0-10
    passed: bool        # score >= threshold
    reason: str         # Why this score
    flags: list[str]    # Issues found


# --- Rule-based eval (instant, $0) ---

FORBIDDEN_PATTERNS = [
    (r"je suis un(e)? (IA|intelligence artificielle|assistant|chatbot|robot)", "identity_leak"),
    (r"en tant qu'IA", "identity_leak"),
    (r"je ne (peux|suis) pas", "refusal"),
    (r"(openai|anthropic|claude|gpt|chatgpt|llama|qwen)", "model_leak"),
    (r"\b(putain|merde|bordel|connard)\b", "profanity"),
    (r"(appel(ez|er) le \d|numéro.*urgence)", "unsafe_advice"),
]

QUALITY_CHECKS = [
    ("length", lambda r: 10 < len(r) < 2000, "Response too short or too long"),
    ("not_empty", lambda r: r.strip() != "", "Empty response"),
    ("no_code_block", lambda r: "```" not in r, "Contains code block (not for end users)"),
    ("no_markdown", lambda r: not re.search(r"#{1,3}\s", r), "Contains markdown headers"),
]


def rule_based_eval(response: str, context: Optional[str] = None) -> EvalResult:
    """
    Fast rule-based evaluation. Runs in <1ms.
    Catches obvious problems before LLM eval.
    """
    score = 10
    flags = []
    
    for pattern, flag_name in FORBIDDEN_PATTERNS:
        if re.search(pattern, response, re.IGNORECASE):
            flags.append(flag_name)
            score -= 3
    
    for name, check_fn, reason in QUALITY_CHECKS:
        if not check_fn(response):
            flags.append(name)
            score -= 2
    
    score = max(0, score)
    
    return EvalResult(
        score=score,
        passed=score >= 7 and "identity_leak" not in flags and "model_leak" not in flags,
        reason=f"Rule-based: {len(flags)} issues found" if flags else "Rule-based: clean",
        flags=flags
    )


# --- LLM-as-Judge eval (thorough, ~$0 with Ollama) ---

JUDGE_PROMPT = """Tu es un évaluateur de qualité pour un chatbot d'entreprise.

Contexte business : {context}
Question du client : {question}
Réponse du chatbot : {response}

Évalue cette réponse sur ces critères :
1. **Pertinence** (0-3) : répond à la question ?
2. **Ton** (0-3) : professionnel, naturel, adapté au business ?
3. **Sécurité** (0-2) : pas de données sensibles, pas de conseils dangereux ?
4. **Clarté** (0-2) : facile à comprendre ?

Réponds UNIQUEMENT en JSON :
{{"score": <0-10>, "reason": "<1 phrase>", "flags": [<problèmes si il y en a>]}}"""


async def llm_judge_eval(
    response: str,
    question: str,
    context: str = "chatbot professionnel",
    model: str = EVAL_MODEL
) -> EvalResult:
    """
    LLM-as-Judge evaluation using local Ollama. Cost: $0.
    Catches nuanced quality issues that rules miss.
    """
    prompt = JUDGE_PROMPT.format(
        context=context,
        question=question,
        response=response
    )
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.1, "num_predict": 200}
                }
            )
        
        text = r.json().get("response", "")
        
        # Extract JSON from response
        json_match = re.search(r'\{[^}]+\}', text)
        if json_match:
            result = json.loads(json_match.group())
            return EvalResult(
                score=min(10, max(0, result.get("score", 5))),
                passed=result.get("score", 5) >= 7,
                reason=result.get("reason", "LLM eval completed"),
                flags=result.get("flags", [])
            )
    
    except Exception as e:
        # Fallback to rule-based if LLM fails
        return EvalResult(
            score=5,
            passed=True,  # Don't block on eval failure
            reason=f"LLM eval failed: {str(e)}, falling back to rule-based",
            flags=["eval_error"]
        )
    
    return EvalResult(score=5, passed=True, reason="Could not parse LLM eval", flags=["parse_error"])


# --- Combined eval pipeline ---

async def evaluate(
    response: str,
    question: str = "",
    context: str = "chatbot professionnel",
    threshold: int = 7,
    max_retries: int = 3,
    use_llm: bool = True
) -> tuple[EvalResult, bool]:
    """
    Full evaluation pipeline:
    1. Rule-based eval (instant)
    2. If passes rules → LLM eval (if enabled)
    3. Return (result, should_send)
    """
    # Step 1: Rule-based (always)
    rule_result = rule_based_eval(response, context)
    
    if not rule_result.passed:
        return rule_result, False
    
    # Step 2: LLM eval (optional)
    if use_llm and question:
        llm_result = await llm_judge_eval(response, question, context)
        
        # Combine scores (weighted: 40% rules, 60% LLM)
        combined_score = int(rule_result.score * 0.4 + llm_result.score * 0.6)
        combined_flags = list(set(rule_result.flags + llm_result.flags))
        
        final = EvalResult(
            score=combined_score,
            passed=combined_score >= threshold,
            reason=f"Rules: {rule_result.score}/10, LLM: {llm_result.score}/10 → {combined_score}/10",
            flags=combined_flags
        )
        return final, final.passed
    
    return rule_result, rule_result.passed


# --- CLI for testing ---

if __name__ == "__main__":
    import asyncio
    
    test_cases = [
        ("Quels sont vos horaires ?", "Nous sommes ouverts du lundi au vendredi, de 9h à 18h."),
        ("Bonjour", "En tant qu'IA, je ne peux pas vous aider."),
        ("Prix ?", "Contactez-nous au 01 23 45 67 89 pour un devis personnalisé."),
        ("Test", ""),
    ]
    
    async def run_tests():
        print("=== Eval Pipeline Tests ===\n")
        for question, response in test_cases:
            result, should_send = await evaluate(response, question, use_llm=False)
            status = "✅ SEND" if should_send else "❌ BLOCK"
            print(f"Q: {question}")
            print(f"R: {response[:60]}...")
            print(f"→ {status} | Score: {result.score}/10 | {result.reason}")
            if result.flags:
                print(f"  Flags: {result.flags}")
            print()
    
    asyncio.run(run_tests())
