from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field


ORKGHostName = Literal["orkg", "sandbox", "incubating"]


class TemplateProperty(BaseModel):
    id: str
    label: str


class TemplateInfo(BaseModel):
    classes: list[str] = Field(default_factory=list)
    properties: list[TemplateProperty] = Field(default_factory=list)


class TemplateDefinition(BaseModel):
    template_name: str
    template_info: TemplateInfo
    sub_templates: list[TemplateDefinition] = Field(
        default_factory=list,
        validation_alias=AliasChoices("sub_templates", "subtemplates", "subtemplate"),
    )


class DatasetInfo(BaseModel):
    dataset_resource: str | dict[str, Any] = Field(
        validation_alias=AliasChoices(
            "dataset_resource", "dataset_resouce", "dataset_id"
        ),
    )
    dataset_class: str | list[str]
    dataset_name: str | None = None
    has_contribution: str

    @property
    def resource_id(self) -> str:
        if isinstance(self.dataset_resource, dict):
            dataset_id = self.dataset_resource.get("id")
            if not dataset_id:
                raise ValueError("dataset_resource object must contain an id.")
            return str(dataset_id)
        return self.dataset_resource

    @property
    def classes(self) -> list[str]:
        if isinstance(self.dataset_class, str):
            return [self.dataset_class]
        return self.dataset_class


def _default_food_templates() -> list[TemplateDefinition]:
    return [
        TemplateDefinition(
            template_name="Food and contribution template",
            template_info=TemplateInfo(
                classes=["C124011", "C77009"],
                properties=[
                    TemplateProperty(id="P62073", label="food component"),
                    TemplateProperty(id="P20080", label="sample"),
                    TemplateProperty(id="P183112", label="source"),
                    TemplateProperty(id="P183114", label="common name"),
                    TemplateProperty(id="P142026", label="food image"),
                ],
            ),
        ),
        TemplateDefinition(
            template_name="Food component template",
            template_info=TemplateInfo(
                classes=["C34009"],
                properties=[
                    TemplateProperty(id="P62093", label="food component name"),
                    TemplateProperty(id="P5086", label="value"),
                ],
            ),
        ),
    ]


class FoodTemplate(BaseModel):
    templates: list[TemplateDefinition] = Field(default_factory=_default_food_templates)
    dataset_info: DatasetInfo | None = None


class UnmatchedPropertyReport(BaseModel):
    property_label: str
    resources: list[str] = Field(default_factory=list)


class ImportedFoodItem(BaseModel):
    index: int
    label: str
    resource_id: str | None = None
    nutrients: int = 0
    unmatched_properties: list[str] = Field(default_factory=list)
    status: Literal["imported", "skipped", "failed", "preview"]
    error: str | None = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "index": 1,
                    "label": "cabbage_fao",
                    "resource_id": None,
                    "nutrients": 117,
                    "unmatched_properties": [
                        "has ingredient",
                        "research problem",
                        "geographical area",
                    ],
                    "status": "preview",
                    "error": None,
                },
            ],
        },
    }


class ImportSummary(BaseModel):
    host: ORKGHostName
    is_from_dataset: bool = False
    dataset_name: str | None = None
    total_items: int
    selected_items: int = 0
    processed_items: int
    skipped_items: int = 0
    failed_items: int = 0
    unmatched_properties: list[UnmatchedPropertyReport] = Field(default_factory=list)
    start: int
    end: int | None = None
    resume_start: int
    dry_run: bool = False
    items: list[ImportedFoodItem] = Field(default_factory=list)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "host": "sandbox",
                    "is_from_dataset": True,
                    "dataset_name": "FAO",
                    "total_items": 1,
                    "selected_items": 1,
                    "processed_items": 1,
                    "skipped_items": 0,
                    "failed_items": 0,
                    "unmatched_properties": [
                        {
                            "property_label": "geographical area",
                            "resources": ["cabbage_fao"],
                        },
                    ],
                    "start": 0,
                    "end": 1,
                    "resume_start": 1,
                    "dry_run": True,
                    "items": [
                        {
                            "index": 1,
                            "label": "cabbage_fao",
                            "resource_id": None,
                            "nutrients": 117,
                            "unmatched_properties": [
                                "has ingredient",
                                "research problem",
                                "geographical area",
                            ],
                            "status": "preview",
                            "error": None,
                        },
                    ],
                },
            ],
        },
    }


class DatasetPreview(BaseModel):
    total_items: int
    first_item: dict[str, Any] | None = None


class ImportJobState(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    total_items: int
    selected_items: int
    start: int
    end: int | None = None
    processed_items: int = 0
    skipped_items: int = 0
    failed_items: int = 0
    resume_start: int
    current_index: int | None = None
    current_label: str | None = None
    percent: float = 0
    message: str = "Queued"
    summary: ImportSummary | None = None
    error: str | None = None
    created_at: str
    updated_at: str
