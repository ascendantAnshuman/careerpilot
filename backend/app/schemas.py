from pydantic import BaseModel, EmailStr, Field


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class TextRequest(BaseModel):
    text: str = Field(min_length=30, max_length=40000)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict] = []
    conversation_id: str
    grounded: bool


class Analysis(BaseModel):
    summary: str
    skills: list[str] = []
    strengths: list[str] = []
    gaps: list[str] = []
    recommendations: list[str] = []


class RoadmapRequest(BaseModel):
    objective: str = Field(min_length=8, max_length=1000)


class InterviewEvaluation(BaseModel):
    score: int = Field(ge=0, le=100)
    strengths: list[str]
    improvements: list[str]
    example_follow_up: str


class InterviewQuestion(BaseModel):
    question: str
    competency: str
    difficulty: str
    guidance: str


class InterviewQuestionSet(BaseModel):
    questions: list[InterviewQuestion]


class JobMatch(BaseModel):
    match_score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    evidence: list[str]
    recommendations: list[str]


class JobMatchRequest(BaseModel):
    resume: str = Field(min_length=30, max_length=30000)
    job_description: str = Field(min_length=30, max_length=30000)


class EvaluationRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    answer: str = Field(min_length=2, max_length=8000)
