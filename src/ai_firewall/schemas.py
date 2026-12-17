from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator

class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=20000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value

class Prediction(BaseModel):
    label: Literal[0, 1]
    injection_probability: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    decision: Literal["allow", "block", "reject"]
