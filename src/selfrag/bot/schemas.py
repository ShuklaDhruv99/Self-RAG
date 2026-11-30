from pydantic import BaseModel, Field
from typing import Literal

class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )

class RelevanceGrade(BaseModel):
    reason: str = Field(..., description="Short reason in 1 line.")
    is_relevant: bool = Field(
        ...,
        description="True ONLY if the document contains info that helps answer the question."
    )

class ChunkRelevance(BaseModel):
    index: int = Field(..., description="The chunk number as given in the input, starting at 1.")
    is_relevant: bool = Field(..., description="True if this chunk helps answer the question.")


class BatchRelevanceGrade(BaseModel):
    verdicts: list[ChunkRelevance] = Field(..., description="One verdict per chunk, in order.")


SupportLabel = Literal["fully_supported", "partially_supported", "no_support"]

class SupportGrade(BaseModel):
    evidence: list[str] = Field(
        default_factory=list,
        description="Up to 3 short verbatim quotes from the context that support the answer. Empty if none."
    )
    is_sup: SupportLabel = Field(
        ...,
        description="fully_supported: every claim is stated in the context. "
                    "partially_supported: core facts are supported but the answer adds a claim or judgment the context does not state. "
                    "no_support: the key claims are not in the context."
    )

UseLabel = Literal['useful', 'not_useful']

class UsefulnessGrade(BaseModel):
    reason: str = Field(..., description="Short reason in 1 line.")
    is_use: UseLabel = Field(
        ...,
        description="useful: the answer directly and specifically addresses the question and gives the user what they asked for. "
                    "not_useful: the answer is off-topic, vague, evasive, only repeats the question, answers a different question, or says it does not know. "
    )



class AnswerGrade(BaseModel):
    """ISSUP and ISUSE from one call."""
    evidence: list[str] = Field(default_factory=list, description="Up to 3 short verbatim context quotes supporting the answer.")
    is_sup: SupportLabel = Field(..., description="fully_supported, partially_supported or no_support, as defined in CHECK 1.")
    reason: str = Field(..., description="Short reason in 1 line for the usefulness verdict.")
    is_use: UseLabel = Field(..., description="useful or not_useful, as defined in CHECK 2.")
