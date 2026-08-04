from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CreditScoreRequest(BaseModel):
    # Numeric features
    age: int = Field(..., ge=18, le=120, description="Age in years")
    duration: int = Field(..., ge=1, le=120, description="Duration of credit in months")
    credit_amount: int = Field(..., ge=1, description="Credit amount in DM")
    
    # Categorical features
    checking_status: Literal['<0', '0<=X<200', '>=200', 'no checking']
    credit_history: Literal['all paid', 'existing paid', 'delayed previously', 'critical/other existing credit']
    purpose: Literal['car (new)', 'car (used)', 'furniture/equipment', 'radio/tv', 'domestic appliances', 'repairs', 'education', 'vacation', 'retraining', 'business', 'other']
    savings_status: Literal['<100', '100<=X<500', '500<=X<1000', '>=1000', 'no known savings']
    employment: Literal['unemployed', '<1', '1<=X<4', '4<=X<7', '>=7']
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 35,
                "duration": 24,
                "credit_amount": 3000,
                "checking_status": "<0",
                "credit_history": "existing paid",
                "purpose": "car (new)",
                "savings_status": "<100",
                "employment": "1<=X<4"
            }
        }
    )

class CreditScoreResponse(BaseModel):
    probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal['LOW', 'MEDIUM', 'HIGH']
    model_version: str
