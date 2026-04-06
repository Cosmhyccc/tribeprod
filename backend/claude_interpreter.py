"""
Claude Interpreter
Uses Claude claude-opus-4-6 with extended thinking to generate natural language
interpretation of TRIBE v2 brain activation data.
"""

import os
import anthropic


SYSTEM_PROMPT = """You are a neuroscience communicator and viral content analyst.
You interpret brain activation data from fMRI-based video analysis to predict
how viewers will respond to content — both consciously and subconsciously.

Your interpretations are insightful, grounded in neuroscience, and written for
a content creator or marketer who understands that brain data = audience behavior.

You write with precision and confidence. No hedging. No fluff. Data-driven storytelling."""


def build_user_prompt(activation_summary: str, virality_score: int, regions: list) -> str:
    # Find top 3 and bottom 2 regions
    sorted_regions = sorted(regions, key=lambda r: r["normalized"], reverse=True)
    top_3 = sorted_regions[:3]
    bottom_2 = sorted_regions[-2:]

    top_str = ", ".join([f"{r['name']} ({r['percent']}%)" for r in top_3])
    bottom_str = ", ".join([f"{r['name']} ({r['percent']}%)" for r in bottom_2])

    return f"""Here is the brain activation data from analyzing this video using the TRIBE v2 neural prediction model:

VIRALITY SCORE: {virality_score}/100

FULL ACTIVATION BREAKDOWN:
{activation_summary}

TOP ACTIVATED REGIONS: {top_str}
LOWEST ACTIVATED REGIONS: {bottom_str}

Please provide a 3-4 paragraph interpretation covering:

1. **Conscious Experience**: What will the viewer consciously notice and feel while watching? Translate the top activations into human experience — sights, sounds, emotions, mental effort.

2. **Neural Systems at Work**: Which brain systems are being engaged and why? Explain what high activation in the top regions means for audience attention and processing. Be specific about what each engaged region predicts about behavior.

3. **Emotional & Behavioral Response**: Based on limbic/reward and emotional activation levels, what emotional state does this video trigger? Will viewers share it, rewatch it, comment, or scroll past? What's the predicted behavioral outcome?

4. **Virality Verdict**: Given the score of {virality_score}/100, deliver a clear verdict. Is this content primed to go viral, perform averagely, or underperform? What is the one highest-leverage change a creator could make to boost the score?

Write in plain English. No bullet points — flowing paragraphs. Be direct and confident."""


def interpret(activation_summary: str, virality_score: int, regions: list) -> str:
    """
    Call Claude claude-opus-4-6 with extended thinking to interpret brain activation data.
    Returns a natural language interpretation string.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return "Error: ANTHROPIC_API_KEY not set in environment."

    client = anthropic.Anthropic(api_key=api_key)
    user_prompt = build_user_prompt(activation_summary, virality_score, regions)

    try:
        response = client.messages.create(
            model="claude-opus-4-5",  # claude-opus-4-6 not yet released, using latest available
            max_tokens=16000,
            thinking={
                "type": "enabled",
                "budget_tokens": 8000,
            },
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": user_prompt}
            ]
        )

        # Extract the text content (skip thinking blocks)
        interpretation = ""
        for block in response.content:
            if block.type == "text":
                interpretation += block.text

        return interpretation.strip()

    except anthropic.APIError as e:
        # Fallback: try without extended thinking (older model compatibility)
        try:
            response = client.messages.create(
                model="claude-opus-4-5",
                max_tokens=2000,
                system=SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": user_prompt}
                ]
            )
            return response.content[0].text.strip()
        except Exception as fallback_err:
            return f"Claude interpretation unavailable: {str(fallback_err)}"
    except Exception as e:
        return f"Claude interpretation error: {str(e)}"
