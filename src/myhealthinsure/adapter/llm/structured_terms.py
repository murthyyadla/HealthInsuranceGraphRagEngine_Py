"""Structured-output schema for term extraction; validated at this adapter boundary."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AnthemSbcStructuredTerms(BaseModel):
    """Clinical terms in a member question, mapped to standard SBC categories."""

    model_config = ConfigDict(extra="ignore")

    extracted_symptoms: list[str] = Field(description="Clinical symptoms or conditions mentioned.")
    standard_sbc_benefits: list[str] = Field(description="SBC terms like 'Specialist visit' or 'Imaging'.")
    plan_years: list[int | None] | None = Field(
        default=None,
        description="Four-digit plan years the question asks about, such as [2025, 2026] for a "
        "comparison. Empty when the question names no year.",
    )

    def valid_plan_years(self) -> list[int]:
        """The plan years without nulls; ClinicalTerms keeps only plausible ones."""
        return [year for year in (self.plan_years or []) if year is not None]


RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "AnthemSbcStructuredTerms",
        "strict": True,
        "schema": {
            "type": "object",
            "description": AnthemSbcStructuredTerms.__doc__,
            "properties": {
                "extracted_symptoms": {"type": "array", "items": {"type": "string"},
                                       "description": "Clinical symptoms or conditions mentioned."},
                "standard_sbc_benefits": {"type": "array", "items": {"type": "string"},
                                          "description": "SBC terms like 'Specialist visit' or 'Imaging'."},
                "plan_years": {"type": "array", "items": {"type": "integer"},
                               "description": "Four-digit plan years the question asks about, such as "
                               "[2025, 2026] for a comparison. Empty when the question names no year."},
            },
            "required": ["extracted_symptoms", "standard_sbc_benefits", "plan_years"],
            "additionalProperties": False,
        },
    },
}
"""OpenAI's structured output (strict JSON schema) for AnthemSbcStructuredTerms."""
