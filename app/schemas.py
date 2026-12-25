from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AccidentAreaEnum(str, Enum):
    URBAN = "Urban"
    RURAL = "Rural"


class ClaimInput(BaseModel):
    """Schema for raw insurance claim payloads prior to feature engineering."""

    model_config = ConfigDict(extra="forbid")

    ClaimantName: str | None = Field(
        default=None,
        max_length=120,
        description="Optional claimant name for tracking and repeat/duplicate checks",
    )
    PolicyNumber: int | None = Field(default=None, ge=1, description="Numeric policy ID")
    RepNumber: int | None = Field(default=None, ge=1, le=16, description="Numeric representative ID")

    Month: Literal[
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    WeekOfMonth: int = Field(..., ge=1, le=5)
    DayOfWeek: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    MonthClaimed: Literal[
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    WeekOfMonthClaimed: int = Field(..., ge=1, le=5)
    DayOfWeekClaimed: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    Year: int = Field(..., ge=1990, le=2026)

    Age: int = Field(..., ge=16, le=110)
    Sex: Literal["Male", "Female"]
    MaritalStatus: Literal["Married", "Single", "Divorced", "Widow"]
    AgeOfPolicyHolder: Literal[
        "16 to 17", "18 to 20", "21 to 25", "26 to 30",
        "31 to 35", "36 to 40", "41 to 50", "51 to 65", "over 65",
    ]
    DriverRating: int = Field(..., ge=1, le=4)
    Make: str = Field(
        ...,
        min_length=2,
        max_length=30,
        pattern=r"^[A-Za-z0-9 &.-]+$",
        description="Vehicle make such as Honda, Toyota, Ford, or Chevrolet",
        json_schema_extra={"examples": ["Toyota", "Honda", "Ford", "Chevrolet"]},
    )
    VehicleCategory: Literal["Sedan", "Sport", "Utility"]
    VehiclePrice: Literal[
        "less than 20000", "20000 to 29000", "30000 to 39000",
        "40000 to 59000", "60000 to 69000", "more than 69000",
    ]
    AgeOfVehicle: Literal[
        "new", "2 years", "3 years", "4 years", "5 years",
        "6 years", "7 years", "more than 7",
    ]
    NumberOfCars: Literal[
        "1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"
    ]

    PolicyType: str = Field(
        ...,
        min_length=2,
        max_length=50,
        pattern=r"^[A-Za-z0-9 &/-]+$",
        description="Policy type such as Sedan - Collision or Sport - Liability",
        json_schema_extra={"examples": ["Sedan - Collision", "Sedan - Liability", "Sport - Collision"]},
    )
    BasePolicy: Literal["Liability", "Collision", "All Perils"]
    Deductible: int = Field(..., ge=0, le=5000)
    AccidentArea: AccidentAreaEnum
    Fault: Literal["Policy Holder", "Third Party"]
    Days_Policy_Accident: Literal[
        "none", "1 to 7", "8 to 15", "15 to 30", "more than 30"
    ]
    Days_Policy_Claim: Literal[
        "none", "1 to 7", "8 to 15", "15 to 30", "more than 30"
    ]
    PastNumberOfClaims: Literal["none", "1", "2 to 4", "more than 4"]
    PoliceReportFiled: Literal["Yes", "No"]
    WitnessPresent: Literal["Yes", "No"]
    AgentType: Literal["External", "Internal"]
    NumberOfSupplements: Literal["none", "1 to 2", "3 to 5", "more than 5"]
    AddressChange_Claim: Literal[
        "no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"
    ]

    @field_validator("ClaimantName")
    @classmethod
    def clean_claimant_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        return cleaned or None

    @field_validator("Make", "PolicyType")
    @classmethod
    def reject_placeholder_strings(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned.lower() in {"string", "str", "test", "unknown", "n/a", "na"}:
            raise ValueError(f"Placeholder value '{value}' is not allowed")
        return cleaned

    @model_validator(mode="after")
    def validate_age_matches_bucket(self) -> "ClaimInput":
        bucket_ranges = {
            "16 to 17": (16, 17),
            "18 to 20": (18, 20),
            "21 to 25": (21, 25),
            "26 to 30": (26, 30),
            "31 to 35": (31, 35),
            "36 to 40": (36, 40),
            "41 to 50": (41, 50),
            "51 to 65": (51, 65),
            "over 65": (66, 110),
        }
        low, high = bucket_ranges[self.AgeOfPolicyHolder]
        if not (low <= self.Age <= high):
            raise ValueError(
                f"Age {self.Age} does not match AgeOfPolicyHolder '{self.AgeOfPolicyHolder}'"
            )
        return self


class FraudPredictionResponse(BaseModel):
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    requires_review: bool
    threshold_used: float
    risk_tier: Literal["auto_approve", "manual_review", "high_priority_siu"]
    repeat_claim_count: int = Field(default=0, ge=0)
    duplicate_claim: bool = False
    details: dict[str, Any] = {}

    @model_validator(mode="after")
    def validate_risk_tier(self) -> "FraudPredictionResponse":
        if self.risk_tier == "auto_approve" and self.fraud_probability > 0.3:
            raise ValueError("Cannot auto-approve high probability fraud cases")
        if self.risk_tier == "auto_approve" and self.requires_review:
            raise ValueError("auto_approve cannot require review")
        if self.risk_tier in {"manual_review", "high_priority_siu"} and not self.requires_review:
            raise ValueError(f"{self.risk_tier} must have requires_review=True")
        return self