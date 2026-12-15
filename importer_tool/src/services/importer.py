import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import requests
from orkg import ORKG

from src.models.importer import (
    FoodTemplate,
    ImportedFoodItem,
    ImportSummary,
    ORKGHostName,
    TemplateDefinition,
    UnmatchedPropertyReport,
)


logger = logging.getLogger(__name__)

HOSTS: dict[ORKGHostName, str] = {
    "orkg": "https://orkg.org",
    "sandbox": "https://sandbox.orkg.org",
    "incubating": "https://incubating.orkg.org",
}


class ORKGClient:
    """Small ORKG API wrapper used by the importer service."""

    TRANSIENT_EXCEPTIONS = (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.SSLError,
    )

    def __init__(self, host: str, email: str, password: str) -> None:
        self.client = ORKG(
            host=host,
            creds=(email, password),
            follow_location=False,
            timeout=30,
        )

    def _call(self, operation: Callable[[], Any], action: str) -> Any:
        attempts = 3
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                return operation()
            except self.TRANSIENT_EXCEPTIONS as exc:
                last_error = exc
                if attempt < attempts:
                    time.sleep(0.75 * attempt)

        raise RuntimeError(
            f"ORKG {action} failed after {attempts} attempts: {last_error}",
        ) from last_error

    @staticmethod
    def _succeeded(response: Any) -> bool:
        if hasattr(response, "succeeded"):
            return bool(response.succeeded)
        if hasattr(response, "all_succeeded"):
            return bool(response.all_succeeded)
        return True

    @staticmethod
    def _content(response: Any) -> Any:
        return getattr(response, "content", None)

    @staticmethod
    def _created_id(response: Any) -> str | None:
        content = ORKGClient._content(response)
        if isinstance(content, dict) and content.get("id"):
            return content["id"]

        url = getattr(response, "url", None)
        if not url:
            return None
        return str(url).rstrip("/").rsplit("/", maxsplit=1)[-1]

    def find_resource(
        self,
        label: str,
        exact: bool = True,
        classes: str | None = None,
    ) -> str | None:
        response = self._call(
            lambda: self.client.resources.get_unpaginated(
                q=label,
                exact=exact,
                size=30,
                include=classes or "",
            ),
            "resource search",
        )

        content = self._content(response)
        if not self._succeeded(response) or not content:
            return None

        return content[0]["id"]

    def create_resource(
        self, label: str, classes: list[str] | None = None
    ) -> str | None:
        response = self._call(
            lambda: self.client.resources.add(label=label, classes=classes or []),
            "resource creation",
        )
        if self._succeeded(response):
            return self._created_id(response)
        return None

    def get_or_create_resource(
        self, label: str, classes: list[str] | None = None
    ) -> str | None:
        resource_id = self.find_resource(label, classes=classes[0] if classes else None)
        if resource_id:
            return resource_id
        return self.create_resource(label, classes)

    def get_or_create_predicate(self, label: str) -> str | None:
        response = self._call(
            lambda: self.client.predicates.get_unpaginated(
                q=label, exact=True, size=10
            ),
            "predicate search",
        )
        content = self._content(response)
        if self._succeeded(response) and content:
            return content[0]["id"]

        created = self._call(
            lambda: self.client.predicates.add(label=label),
            "predicate creation",
        )
        if self._succeeded(created):
            return self._created_id(created)
        return None

    def create_literal(self, value: str, datatype: str) -> str | None:
        response = self._call(
            lambda: self.client.literals.add(label=value, datatype=datatype),
            "literal creation",
        )
        if self._succeeded(response):
            return self._created_id(response)
        return None

    def statement_exists(
        self, subject_id: str, predicate_id: str, object_id: str
    ) -> bool:
        response = self._call(
            lambda: self.client.statements.get_by_subject(
                subject_id=subject_id, size=200
            ),
            "statement lookup",
        )
        if not self._succeeded(response):
            return False

        for statement in self._content(response) or []:
            if (
                statement["predicate"]["id"] == predicate_id
                and statement["object"]["id"] == object_id
            ):
                return True

        return False

    def literal_statement_exists(
        self,
        subject_id: str,
        predicate_id: str,
        value: str,
        datatype: str | None = None,
    ) -> bool:
        response = self._call(
            lambda: self.client.statements.get_by_subject(
                subject_id=subject_id, size=200
            ),
            "literal statement lookup",
        )
        if not self._succeeded(response):
            return False

        for statement in self._content(response) or []:
            if not isinstance(statement, dict):
                continue
            if statement.get("predicate", {}).get("id") != predicate_id:
                continue

            statement_object = statement.get("object", {})
            if not self._is_literal_object(statement_object):
                continue

            if self._literal_value(statement_object) != value:
                continue

            if datatype and not self._datatypes_match(
                self._literal_datatype(statement_object), datatype
            ):
                continue

            return True

        return False

    @staticmethod
    def _is_literal_object(statement_object: dict[str, Any]) -> bool:
        object_type = str(statement_object.get("_class") or "").lower()
        object_id = str(statement_object.get("id") or "")
        return (
            "literal" in object_type
            or statement_object.get("datatype") is not None
            or object_id.startswith("L")
        )

    @staticmethod
    def _literal_value(statement_object: dict[str, Any]) -> str | None:
        for key in ("label", "value", "_label"):
            value = statement_object.get(key)
            if value is not None:
                return str(value)
        return None

    @staticmethod
    def _literal_datatype(statement_object: dict[str, Any]) -> str | None:
        datatype = statement_object.get("datatype")
        if isinstance(datatype, dict):
            datatype_id = datatype.get("id") or datatype.get("label")
            return str(datatype_id) if datatype_id else None
        return str(datatype) if datatype else None

    @staticmethod
    def _datatypes_match(existing: str | None, expected: str) -> bool:
        if existing in (None, ""):
            return True
        return ORKGClient._datatype_key(existing) == ORKGClient._datatype_key(expected)

    @staticmethod
    def _datatype_key(datatype: str) -> str:
        datatype = datatype.strip()
        if "#" in datatype:
            datatype = datatype.rsplit("#", maxsplit=1)[-1]
        if "/" in datatype:
            datatype = datatype.rstrip("/").rsplit("/", maxsplit=1)[-1]
        if ":" in datatype:
            datatype = datatype.rsplit(":", maxsplit=1)[-1]
        return datatype.lower()

    def safe_add_statement(
        self, subject_id: str, predicate_id: str, object_id: str
    ) -> str | None:
        if self.statement_exists(subject_id, predicate_id, object_id):
            return None

        response = self._call(
            lambda: self.client.statements.add(
                subject_id=subject_id,
                predicate_id=predicate_id,
                object_id=object_id,
            ),
            "statement creation",
        )
        if self._succeeded(response):
            return self._created_id(response)
        return None


class ORKGImporter:
    """Food importer generalized through templates and field mappings."""

    def __init__(
        self,
        orkg: ORKGClient | None = None,
        template: FoodTemplate | None = None,
    ) -> None:
        self.orkg = orkg
        self.template = template or FoodTemplate()

    LABEL_ALIASES: dict[str, tuple[str, ...]] = {
        "food_component": ("nutrients", "components", "food_components"),
        "component": ("nutrients", "components", "food_components"),
        "food_component_name": ("name",),
        "component_name": ("name",),
        "common_name": (
            "food_name",
            "usda_name",
            "name",
            "food_class",
        ),
        "name": (
            "food_name",
            "usda_name",
            "name",
            "food_class",
        ),
        "food_name": ("food_name",),
        "sample": ("portion",),
        "portion": ("portion",),
        "source": ("usda_source", "source"),
        "food_image": ("image",),
        "image": ("image",),
        "has_ingredient": ("ingredients",),
        "ingredient": ("ingredients",),
        "has_description": ("description",),
        "description": ("description",),
        "geographical_area": ("geographical_area", "area"),
        "research_problem": ("research_problem",),
        "value": ("value",),
        "unit": ("unit",),
    }

    @staticmethod
    def normalize(label: str) -> str:
        label = unicodedata.normalize("NFKD", label)
        label = "".join(char for char in label if not unicodedata.combining(char))
        label = label.lower().strip()
        label = label.replace("&", "and")
        label = re.sub(r"[ \-_/']", "_", label)
        label = re.sub(r"[^a-z0-9_]", "", label)
        label = re.sub(r"_+", "_", label)
        return label.strip("_")

    @staticmethod
    def load_dataset(path: str | Path) -> list[dict[str, Any]]:
        with Path(path).open("r", encoding="utf-8") as file:
            return ORKGImporter.validate_dataset(json.load(file))

    @staticmethod
    def load_template(path: str | Path) -> FoodTemplate:
        with Path(path).open("r", encoding="utf-8") as file:
            return ORKGImporter.parse_template(json.load(file))

    @staticmethod
    def parse_template(payload: Any) -> FoodTemplate:
        if isinstance(payload, dict) and "templates" in payload:
            template = FoodTemplate.model_validate(payload)
        elif isinstance(payload, list):
            templates: list[dict[str, Any]] = []
            dataset_info: dict[str, Any] | None = None

            for entry in payload:
                if not isinstance(entry, dict):
                    raise ValueError("Template JSON list must contain objects.")
                if "template_name" in entry:
                    templates.append(entry)
                elif "dataset_info" in entry:
                    dataset_info = entry["dataset_info"]

            template = FoodTemplate.model_validate(
                {"templates": templates, "dataset_info": dataset_info},
            )
        else:
            raise ValueError(
                "Template JSON must be a list or an object with a templates key."
            )

        if not template.templates:
            raise ValueError("Food import requires at least a resource template.")

        return template

    @staticmethod
    def validate_dataset(data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, list):
            raise ValueError("Dataset JSON must contain a list of objects.")

        invalid_items = [
            index
            for index, item in enumerate(data, start=1)
            if not isinstance(item, dict)
        ]
        if invalid_items:
            raise ValueError(
                f"Dataset items must be objects. Invalid indexes: {invalid_items}"
            )

        return data

    def import_food_dataset(
        self,
        dataset: list[dict[str, Any]],
        dataset_name: str | None,
        host: ORKGHostName,
        is_from_dataset: bool = False,
        start: int = 0,
        end: int | None = None,
        delay_seconds: float = 0.5,
        dry_run: bool = False,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> ImportSummary:
        selected = dataset[start:end]
        selected_items = len(selected)
        summary = ImportSummary(
            host=host,
            is_from_dataset=self._should_link_dataset(is_from_dataset),
            dataset_name=self._dataset_name(dataset_name),
            total_items=len(dataset),
            selected_items=selected_items,
            processed_items=0,
            skipped_items=0,
            failed_items=0,
            start=start,
            end=end,
            resume_start=start,
            dry_run=dry_run,
        )
        unmatched_by_property: dict[str, list[str]] = {}

        self._publish_progress(
            progress_callback,
            {
                "phase": "start",
                "message": f"Import started for {selected_items} item(s).",
                "total_items": len(dataset),
                "selected_items": selected_items,
                "start": start,
                "end": end,
                "resume_start": start,
                "processed_items": 0,
                "skipped_items": 0,
                "failed_items": 0,
                "percent": 0,
            },
        )
        logger.info(
            "Import started host=%s dry_run=%s start=%s end=%s selected=%s total=%s",
            host,
            dry_run,
            start,
            end,
            selected_items,
            len(dataset),
        )

        for offset, item in enumerate(selected, start=start):
            current_number = offset - start + 1
            self._publish_progress(
                progress_callback,
                {
                    "phase": "item_start",
                    "message": (
                        f"Processing item {current_number}/{selected_items} "
                        f"(dataset index {offset + 1})."
                    ),
                    "current_index": offset + 1,
                    "resume_start": summary.resume_start,
                    "processed_items": summary.processed_items,
                    "skipped_items": summary.skipped_items,
                    "failed_items": summary.failed_items,
                    "percent": self._percent(current_number - 1, selected_items),
                },
            )
            logger.info(
                "Import progress %s item=%s/%s dataset_index=%s resume_start=%s",
                self._progress_bar(current_number - 1, selected_items),
                current_number,
                selected_items,
                offset + 1,
                summary.resume_start,
            )

            result = self._import_food_item(
                item,
                dataset_name,
                offset + 1,
                dry_run,
                is_from_dataset,
            )
            summary.items.append(result)
            if result.status in {"imported", "preview"}:
                summary.processed_items += 1
                summary.resume_start = offset + 1
            elif result.status == "skipped":
                summary.skipped_items += 1
                summary.resume_start = offset + 1
            elif result.status == "failed":
                summary.failed_items += 1
                summary.resume_start = offset
            else:
                summary.resume_start = offset + 1
            self._collect_unmatched_properties(unmatched_by_property, result)
            self._publish_progress(
                progress_callback,
                {
                    "phase": "item_done",
                    "message": (
                        f"{result.status.title()} item {current_number}/"
                        f"{selected_items}: {result.label or 'unlabeled item'}."
                    ),
                    "current_index": result.index,
                    "current_label": result.label,
                    "resume_start": summary.resume_start,
                    "processed_items": summary.processed_items,
                    "skipped_items": summary.skipped_items,
                    "failed_items": summary.failed_items,
                    "percent": self._percent(current_number, selected_items),
                },
            )
            logger.info(
                "Import progress %s item=%s/%s dataset_index=%s status=%s "
                "label=%s resume_start=%s",
                self._progress_bar(current_number, selected_items),
                current_number,
                selected_items,
                result.index,
                result.status,
                result.label or "<empty>",
                summary.resume_start,
            )
            if not dry_run and delay_seconds > 0:
                time.sleep(delay_seconds)

        summary.unmatched_properties = [
            UnmatchedPropertyReport(property_label=label, resources=resources)
            for label, resources in unmatched_by_property.items()
        ]
        self._publish_progress(
            progress_callback,
            {
                "phase": "complete",
                "message": "Import complete.",
                "current_index": summary.items[-1].index if summary.items else None,
                "current_label": summary.items[-1].label if summary.items else None,
                "resume_start": summary.resume_start,
                "processed_items": summary.processed_items,
                "skipped_items": summary.skipped_items,
                "failed_items": summary.failed_items,
                "percent": 100 if selected_items else 0,
                "summary": summary,
            },
        )
        logger.info(
            "Import complete processed=%s skipped=%s failed=%s selected=%s "
            "resume_start=%s",
            summary.processed_items,
            summary.skipped_items,
            summary.failed_items,
            selected_items,
            summary.resume_start,
        )
        return summary

    @staticmethod
    def _publish_progress(
        callback: Callable[[dict[str, Any]], None] | None,
        payload: dict[str, Any],
    ) -> None:
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            logger.exception("Import progress callback failed.")

    @staticmethod
    def _percent(done: int, total: int) -> float:
        if total <= 0:
            return 0
        return round((done / total) * 100, 2)

    @staticmethod
    def _progress_bar(done: int, total: int, width: int = 24) -> str:
        if total <= 0:
            return "[------------------------] 0.00%"
        filled = min(width, round((done / total) * width))
        bar = "#" * filled + "-" * (width - filled)
        return f"[{bar}] {ORKGImporter._percent(done, total):.2f}%"

    def _import_food_item(
        self,
        item: dict[str, Any],
        dataset_name: str | None,
        index: int,
        dry_run: bool,
        is_from_dataset: bool,
    ) -> ImportedFoodItem:
        label = ""
        try:
            label_value = self._resource_label_value(item)
            label = self._resource_label(label_value, dataset_name, is_from_dataset)
            component_property = self._component_property(item)
            component_template = (
                self._associated_template(component_property)
                if component_property
                else None
            )
            component_items = self._component_items(
                item, component_property, component_template
            )
            unmatched_properties = self._unmatched_properties(
                item,
                component_items,
                component_property,
                component_template,
            )

            if dry_run:
                return ImportedFoodItem(
                    index=index,
                    label=label,
                    nutrients=len(component_items),
                    unmatched_properties=unmatched_properties,
                    status="preview",
                )

            if self.orkg is None:
                raise ValueError("ORKG client is required when dry_run is false.")

            food_id = self.orkg.get_or_create_resource(
                label, self._resource_template().template_info.classes
            )
            if not food_id:
                return ImportedFoodItem(
                    index=index,
                    label=label,
                    unmatched_properties=unmatched_properties,
                    status="skipped",
                    error="Could not create or retrieve the resource in ORKG.",
                )

            self._add_resource_properties(food_id, item, self._resource_template())
            self._add_associated_resources(
                food_id, label, item, self._resource_template()
            )
            if self._should_link_dataset(is_from_dataset):
                self._link_to_dataset(label)
            return ImportedFoodItem(
                index=index,
                label=label,
                resource_id=food_id,
                nutrients=len(component_items),
                unmatched_properties=unmatched_properties,
                status="imported",
            )
        except Exception as exc:
            return ImportedFoodItem(
                index=index,
                label=label,
                status="failed",
                error=str(exc),
            )

    def _resource_label(
        self,
        label_value: str,
        dataset_name: str | None,
        is_from_dataset: bool,
    ) -> str:
        normalized_label = self.normalize(label_value)
        dataset_name = self._dataset_name(dataset_name)
        if not self._should_link_dataset(is_from_dataset):
            return normalized_label
        if not dataset_name:
            raise ValueError("dataset_name is required when is_from_dataset is true.")
        return f"{normalized_label}_{dataset_name.lower()}"

    def _resource_label_value(self, item: dict[str, Any]) -> str:
        for label in ("food class", "common name", "food name", "name"):
            key = self._match_key(label, item)
            if key is not None and item[key] not in (None, ""):
                return str(item[key])
        raise ValueError(
            "Could not match a resource label field from the template/data."
        )

    def _collect_unmatched_properties(
        self,
        unmatched_by_property: dict[str, list[str]],
        item: ImportedFoodItem,
    ) -> None:
        if not item.label:
            return
        for property_label in item.unmatched_properties:
            resources = unmatched_by_property.setdefault(property_label, [])
            if item.label not in resources:
                resources.append(item.label)

    def _unmatched_properties(
        self,
        item: dict[str, Any],
        components: list[dict[str, Any]],
        component_property: Any | None,
        component_template: TemplateDefinition | None,
    ) -> list[str]:
        unmatched: list[str] = []

        for prop in self._resource_template().template_info.properties:
            if prop == component_property:
                if not components:
                    unmatched.append(prop.label)
                continue

            key = self._match_key(prop.label, item)
            if key is None or item[key] in (None, "", []):
                unmatched.append(prop.label)

        if component_template is not None:
            for index, component in enumerate(components, start=1):
                for prop in component_template.template_info.properties:
                    key = self._match_key(prop.label, component)
                    if key is None or component[key] in (None, "", []):
                        unmatched.append(f"{prop.label} #{index}")

        return unmatched

    def _add_resource_properties(
        self,
        resource_id: str,
        item: dict[str, Any],
        template: TemplateDefinition,
    ) -> None:
        for prop in template.template_info.properties:
            if self._associated_template(prop, template) is not None:
                continue

            key = self._match_key(prop.label, item)
            if key is None:
                continue

            value = self._linked_property_value(prop.label, item, key)
            self._add_value(resource_id, prop.id, value, self._datatype_for_key(key))

    def _add_associated_resources(
        self,
        resource_id: str,
        parent_label: str,
        item: dict[str, Any],
        template: TemplateDefinition,
    ) -> None:
        for prop in template.template_info.properties:
            linked_template = self._associated_template(prop, template)
            if linked_template is None:
                continue

            key = self._match_key(prop.label, item)
            if key is None:
                continue

            for linked_item in self._linked_items(item[key], linked_template):
                linked_label = self._linked_resource_label(
                    linked_item, linked_template, prop, parent_label
                )
                linked_id = self.orkg.get_or_create_resource(
                    linked_label,
                    linked_template.template_info.classes,
                )
                if not linked_id:
                    continue

                self.orkg.safe_add_statement(resource_id, prop.id, linked_id)
                self._add_resource_properties(linked_id, linked_item, linked_template)
                self._add_associated_resources(
                    linked_id, linked_label, linked_item, linked_template
                )

    def _link_to_dataset(self, food_label: str) -> None:
        dataset_info = self.template.dataset_info
        if dataset_info is None:
            return

        food_id = self.orkg.find_resource(food_label)
        if not food_id:
            return

        self.orkg.safe_add_statement(
            dataset_info.resource_id,
            dataset_info.has_contribution,
            food_id,
        )

    def _add_literal(
        self,
        subject_id: str,
        predicate_id: str,
        value: str,
        datatype: str = "xsd:string",
    ) -> None:
        if self.orkg.literal_statement_exists(
            subject_id, predicate_id, value, datatype
        ):
            logger.info(
                "Skipping duplicate literal statement subject=%s predicate=%s value=%s",
                subject_id,
                predicate_id,
                value,
            )
            return

        literal_id = self.orkg.create_literal(value, datatype)
        if literal_id:
            self.orkg.safe_add_statement(subject_id, predicate_id, literal_id)

    def _add_value(
        self,
        subject_id: str,
        predicate_id: str,
        value: Any,
        datatype: str = "xsd:string",
    ) -> None:
        if value in (None, ""):
            return
        if isinstance(value, list):
            for item in value:
                self._add_value(subject_id, predicate_id, item, datatype)
            return
        if isinstance(value, dict):
            return
        self._add_literal(subject_id, predicate_id, str(value), datatype)

    def _resource_template(self) -> TemplateDefinition:
        if len(self.template.templates) < 1:
            raise ValueError("Missing resource template.")
        return self.template.templates[0]

    def _component_property(self, item: dict[str, Any]) -> Any | None:
        for prop in self._resource_template().template_info.properties:
            key = self._match_key(prop.label, item)
            if key is None:
                continue
            value = item[key]
            if isinstance(value, list) and all(
                isinstance(entry, dict) for entry in value
            ):
                return prop
        return None

    def _component_items(
        self,
        item: dict[str, Any],
        component_property: Any | None,
        component_template: TemplateDefinition | None,
    ) -> list[dict[str, Any]]:
        if component_property is None or component_template is None:
            return []
        prop = component_property
        key = self._match_key(prop.label, item)
        if key is None:
            return []
        value = item[key]
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError(f"Field '{key}' must be a list.")
        if not all(isinstance(component, dict) for component in value):
            raise ValueError(f"Field '{key}' must contain objects.")
        return [
            component
            for component in value
            if self._has_importable_component_value(component, component_template)
        ]

    def _has_importable_component_value(
        self,
        component: dict[str, Any],
        component_template: TemplateDefinition | None = None,
    ) -> bool:
        component_template = component_template or self._template_by_key(
            "food_component"
        )
        if component_template is None:
            return True
        for prop in component_template.template_info.properties:
            if self.normalize(prop.label) != "value":
                continue
            key = self._match_key(prop.label, component)
            return key is not None and component[key] not in (None, "")
        return True

    def _component_label_value(self, component: dict[str, Any]) -> str:
        component_template = self._template_by_key("food_component")
        props = (
            component_template.template_info.properties if component_template else []
        )
        for prop in props:
            key = self._match_key(prop.label, component)
            if key is not None and self._is_name_label(prop.label):
                return str(component[key])
        key = self._match_key("name", component)
        if key is None:
            raise ValueError("Missing required component name.")
        return str(component[key])

    def _component_property_value(
        self, label: str, component: dict[str, Any], key: str
    ) -> Any:
        value = component[key]
        unit_key = self._match_key("unit", component)
        unit = component.get(unit_key) if unit_key else None
        if self.normalize(label) == "value" and unit:
            return f"{value or 0} {unit}"
        return value

    def _associated_template(
        self,
        prop: Any,
        parent_template: TemplateDefinition | None = None,
    ) -> TemplateDefinition | None:
        property_key = self._template_key(prop.label)
        candidates = (
            parent_template.sub_templates
            if parent_template is not None and parent_template.sub_templates
            else self._all_templates()[1:]
        )
        for template in candidates:
            template_key = self._template_key(template.template_name)
            if self._template_keys_match(property_key, template_key):
                return template
        return None

    def _all_templates(self) -> list[TemplateDefinition]:
        flattened: list[TemplateDefinition] = []

        def visit(template: TemplateDefinition) -> None:
            flattened.append(template)
            for sub_template in template.sub_templates:
                visit(sub_template)

        for template in self.template.templates:
            visit(template)
        return flattened

    def _template_by_key(self, key: str) -> TemplateDefinition | None:
        target_key = self._template_key(key)
        for template in self._all_templates():
            if self._template_keys_match(
                target_key, self._template_key(template.template_name)
            ):
                return template
        return None

    def _template_key(self, label: str) -> str:
        normalized = self.normalize(label)
        for suffix in ("_template", "_resource"):
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)]
        for prefix in ("has_",):
            if normalized.startswith(prefix):
                normalized = normalized.removeprefix(prefix)
        return normalized

    def _template_keys_match(self, property_key: str, template_key: str) -> bool:
        property_keys = self._key_variants(property_key)
        template_keys = self._key_variants(template_key)
        for prop_key in property_keys:
            for tmpl_key in template_keys:
                if prop_key == tmpl_key:
                    return True
                if tmpl_key.endswith(f"_{prop_key}") or prop_key.endswith(
                    f"_{tmpl_key}"
                ):
                    return True
        return False

    def _key_variants(self, key: str) -> set[str]:
        variants = {key}
        if key.endswith("s") and len(key) > 1:
            variants.add(key[:-1])
        for prefix in ("food_",):
            if key.startswith(prefix):
                variants.add(key.removeprefix(prefix))
        return variants

    def _linked_items(
        self, value: Any, template: TemplateDefinition
    ) -> list[dict[str, Any]]:
        if value in (None, ""):
            return []

        if isinstance(value, list):
            items = [
                item
                if isinstance(item, dict)
                else self._scalar_linked_item(item, template)
                for item in value
                if item not in (None, "")
            ]
            if self._template_key(template.template_name) == "food_component":
                return [
                    item
                    for item in items
                    if self._has_importable_component_value(item, template)
                ]
            return items

        if isinstance(value, dict):
            return [value]

        return [self._scalar_linked_item(value, template)]

    def _scalar_linked_item(
        self, value: Any, template: TemplateDefinition
    ) -> dict[str, Any]:
        template_key = self._template_key(template.template_name)
        item = {
            template_key: value,
            "common_name": value,
            "name": value,
        }
        for variant in self._key_variants(template_key):
            item[variant] = value
        return item

    def _linked_resource_label(
        self,
        linked_item: dict[str, Any],
        template: TemplateDefinition,
        parent_property: Any,
        parent_label: str,
    ) -> str:
        if self._template_key(template.template_name) == "food_component":
            return f"{self.normalize(self._component_label_value(linked_item))}_{parent_label}"

        label_value = self._linked_label_value(linked_item, template, parent_property)
        return self.normalize(label_value)

    def _linked_label_value(
        self,
        linked_item: dict[str, Any],
        template: TemplateDefinition,
        parent_property: Any,
    ) -> str:
        for prop in template.template_info.properties:
            key = self._match_key(prop.label, linked_item)
            if key is not None and linked_item[key] not in (None, ""):
                return str(linked_item[key])

        key = self._match_key(parent_property.label, linked_item)
        if key is not None and linked_item[key] not in (None, ""):
            return str(linked_item[key])

        for value in linked_item.values():
            if value not in (None, "") and not isinstance(value, (dict, list)):
                return str(value)

        raise ValueError(
            f"Could not create a label for linked template '{template.template_name}'."
        )

    def _linked_property_value(
        self, label: str, linked_item: dict[str, Any], key: str
    ) -> Any:
        if self.normalize(label) == "value":
            return self._component_property_value(label, linked_item, key)
        return linked_item[key]

    def _match_key(self, label: str, item: dict[str, Any]) -> str | None:
        normalized_label = self.normalize(label)
        aliases = self.LABEL_ALIASES.get(normalized_label, ())
        for alias in aliases:
            if alias in item:
                return alias

        normalized_keys = {self.normalize(key): key for key in item}
        if normalized_label in normalized_keys:
            return normalized_keys[normalized_label]

        candidates = self._label_candidates(normalized_label)
        for candidate in candidates:
            if candidate in normalized_keys:
                return normalized_keys[candidate]

        for normalized_key, key in normalized_keys.items():
            if normalized_key in candidates or normalized_key in normalized_label:
                return key

        fuzzy_key = self._fuzzy_key(normalized_label, normalized_keys)
        if fuzzy_key is not None:
            return fuzzy_key

        return None

    def _fuzzy_key(
        self, normalized_label: str, normalized_keys: dict[str, str]
    ) -> str | None:
        best_key: str | None = None
        best_score = 0.0
        for normalized_key, original_key in normalized_keys.items():
            score = SequenceMatcher(None, normalized_label, normalized_key).ratio()
            if score > best_score:
                best_score = score
                best_key = original_key

        if best_score >= 0.78:
            return best_key
        return None

    def _label_candidates(self, normalized_label: str) -> set[str]:
        candidates = {normalized_label}
        for prefix in ("has_", "food_", "common_"):
            if normalized_label.startswith(prefix):
                candidates.add(normalized_label.removeprefix(prefix))
        return candidates

    def _is_name_label(self, label: str) -> bool:
        normalized_label = self.normalize(label)
        return normalized_label in {"name", "food_component_name", "component_name"}

    def _datatype_for_key(self, key: str) -> str:
        if self.normalize(key) in {"source", "usda_source", "image", "food_image"}:
            return "xsd:uri"
        return "xsd:string"

    def _should_link_dataset(self, is_from_dataset: bool) -> bool:
        return self.template.dataset_info is not None or is_from_dataset

    def _dataset_name(self, dataset_name: str | None) -> str | None:
        if self.template.dataset_info is not None:
            return self.template.dataset_info.dataset_name
        if dataset_name:
            return dataset_name
        return None

    def _required_str(self, item: dict[str, Any], path: str) -> str:
        value = self._value_at(item, path)
        if value in (None, ""):
            raise ValueError(f"Missing required field '{path}'.")
        return str(value)

    def _optional_str(self, item: dict[str, Any], path: str) -> str | None:
        value = self._value_at(item, path)
        if value in (None, ""):
            return None
        return str(value)

    @staticmethod
    def _value_at(item: dict[str, Any], path: str) -> Any:
        current: Any = item
        for part in path.split("."):
            if not isinstance(current, dict) or part not in current:
                return None
            current = current[part]
        return current
