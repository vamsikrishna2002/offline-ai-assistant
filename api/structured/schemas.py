from pydantic import BaseModel, field_validator
from typing import Literal, Optional
from api.structured.extractor import register_example


class SentimentResult(BaseModel):
    """Schema for sentiment classification tasks."""
    text: str
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: Literal["high", "medium", "low"]
    reasoning: str

    @field_validator("sentiment")
    @classmethod
    def sentiment_must_be_valid(cls, v):
        valid = {"positive", "negative", "neutral"}
        if v.lower() not in valid:
            raise ValueError(f"sentiment must be one of {valid}, got '{v}'")
        return v.lower()

    @field_validator("confidence")
    @classmethod
    def confidence_must_be_valid(cls, v):
        valid = {"high", "medium", "low"}
        if v.lower() not in valid:
            raise ValueError(f"confidence must be one of {valid}, got '{v}'")
        return v.lower()


class EntityExtraction(BaseModel):
    """Schema for extracting structured info from a sentence."""
    name: str
    age: Optional[int] = None
    job: Optional[str] = None
    city: Optional[str] = None

    @field_validator("age")
    @classmethod
    def age_must_be_realistic(cls, v):
        if v is not None and not (0 < v < 120):
            raise ValueError(f"age {v} is not realistic")
        return v


class FactAnswer(BaseModel):
    """Schema for factual question answering."""
    answer: str
    confidence: Literal["high", "medium", "low"]
    reasoning: str


class CodeReview(BaseModel):
    """Schema for code review tasks."""
    has_bug: bool
    bug_description: Optional[str] = None
    suggested_fix: Optional[str] = None
    severity: Literal["none", "low", "medium", "high"]


# Register concrete filled-in examples for each schema.
# These are shown in the prompt instead of the raw JSON schema,
# which is far more reliable with smaller local models.
register_example(SentimentResult, '''{
  "text": "I absolutely loved the film!",
  "sentiment": "positive",
  "confidence": "high",
  "reasoning": "Strong positive language: 'absolutely loved'."
}''')

register_example(EntityExtraction, '''{
  "name": "Alice",
  "age": 32,
  "job": "engineer",
  "city": "London"
}''')

register_example(FactAnswer, '''{
  "answer": "Paris",
  "confidence": "high",
  "reasoning": "Paris has been the capital of France since 987 AD."
}''')

register_example(CodeReview, '''{
  "has_bug": true,
  "bug_description": "Division by zero when denominator is 0.",
  "suggested_fix": "Add a check: if denominator == 0: return None",
  "severity": "high"
}''')
