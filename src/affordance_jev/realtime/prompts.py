"""Validate the three editable Valen direct-role prompt templates."""

import json
from copy import deepcopy
from pathlib import Path
from string import Formatter


FRIDGE_GAP_PROMPT = "dark vertical gap on white surface"


def uses_fridge_gap(source, settings, camera_id):
    return (source == "sam3" and camera_id == "left_wrist" and settings.get("direct_object", False)
            and settings["object"].strip().lower() == FRIDGE_GAP_PROMPT)


def is_bottle(name):
    return name.strip().lower().replace("_", " ") in ("bottle", "milk bottle", "牛奶瓶", "瓶子")


def uses_bottle_body(source, settings):
    return (source == "sam3" and not settings.get("direct_object") and is_bottle(settings["object"])
            and settings["action"].strip().lower() == "grasp")


def load_defaults(path, profile="standard"):
    defaults = json.loads(Path(path).read_text(encoding="utf-8"))
    orin_prompts = defaults.pop("orin_prompts", {})
    if profile == "orin":
        defaults["prompts"].update(orin_prompts)
    return defaults


def validate_settings(settings):
    result = deepcopy(settings)
    if not isinstance(result, dict):
        raise ValueError("查询设置必须是对象")
    part = result.pop("instance_prompt", "")
    if not isinstance(part, str) or len(part) > 120 or any(ord(c) < 32 for c in part):
        raise ValueError("目标部件需要 0–120 个可打印字符")
    # Old clients sent the instance target in a separate field.
    direct = result.pop("direct_object", None)
    if direct is None:
        direct = bool(part.strip())
        if direct:
            result["object"] = part.strip()
    if type(direct) is not bool:
        raise ValueError("direct_object 必须为 true 或 false")
    if set(result) != {"object", "action", "definition", "prompts"}:
        raise ValueError("需要 object、action、definition 和 prompts")
    for key, limit in (("object", 120), ("action", 80)):
        value = result[key]
        if (
            not isinstance(value, str)
            or (not value.strip() and not (direct and key == "action"))
            or len(value) > limit
            or any(ord(c) < 32 for c in value)
        ):
            raise ValueError(f"{key} 需要 1–{limit} 个可打印字符")
        result[key] = value.strip()
    if result["definition"] != "":
        raise ValueError("direct_role 使用物体和操作，definition 必须留空")
    prompts = result["prompts"]
    if not isinstance(prompts, dict) or set(prompts) != {
        "function_context",
        "function_point",
        "function_question",
    }:
        raise ValueError("需要完整的功能判断模板")
    for key, template in prompts.items():
        if not isinstance(template, str) or not template.strip() or len(template) > 6000:
            raise ValueError(f"{key} 需要 1–6000 个字符")
        for _, field, spec, conversion in Formatter().parse(template):
            if field is not None and (field not in ("object", "action", "region_id") or spec or conversion):
                raise ValueError(f"{key} 含有无效占位符 {field}")
    result["direct_object"] = direct
    return result
