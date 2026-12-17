from pydantic import BaseModel, Field


class RunCreate(BaseModel):
    idea: str = Field(min_length=3, max_length=2000)
    goal: str | None = None
    level: str = "undergraduate"


class SteerInput(BaseModel):
    message: str = Field(min_length=2, max_length=1000)


class RerollPapersInput(BaseModel):
    exclude_ids: list[str] = Field(default_factory=list)


class BatchRerollInput(BaseModel):
    batch_id: str


class DeepDiveInput(BaseModel):
    idea_text: str = Field(min_length=5, max_length=2000)


class ProposalInput(BaseModel):
    idea_text: str = Field(min_length=5, max_length=2000)


class ProposalReviewInput(BaseModel):
    idea_text: str = Field(min_length=5, max_length=2000)
    review: str = Field(min_length=30, max_length=30000)


class SubtopicsUpdate(BaseModel):
    subtopics: list[str] = Field(min_length=1, max_length=12)


class IdeaCorrectInput(BaseModel):
    summary: str = Field(min_length=5, max_length=2000)  # ideas are stored up to 600 chars; a student may lengthen one
