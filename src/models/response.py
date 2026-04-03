from pydantic import BaseModel


class ResponseSchema(BaseModel):
    reasoning: str
    value: float
