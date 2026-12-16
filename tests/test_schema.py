import json

from intel.llm import inline_json_schema
from intel.schemas import CompanyIntelLLM


def test_tool_schema_inlines_nested_models():
    schema = inline_json_schema(CompanyIntelLLM.model_json_schema())
    encoded = json.dumps(schema)
    assert "$ref" not in encoded and "$defs" not in encoded
    assert "company_overview" in schema["properties"]
    leader = schema["properties"]["leadership"]["items"]
    assert "name" in leader["properties"]
    assert "linkedin_url" in leader["properties"]
