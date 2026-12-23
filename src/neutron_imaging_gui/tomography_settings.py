"""Transfer tomography processing choices independently of a workspace or run."""
import json
from pathlib import Path

SCHEMA = "neutron-imaging-gui/tomography-settings-v1"
_FIELDS = {
    "loading": ("binning", "crop", "stride", "max_projections"),
    "geometry": ("correction", "estimator"),
    "reconstruction": ("backend", "method", "num_iter", "preconditioner", "regularization", "pad_each"),
}


def encode_tomography_settings(recipe):
    settings = {"schema": SCHEMA, "preparation": recipe["preparation"]}
    for section, keys in _FIELDS.items():
        settings[section] = {key: recipe[section][key] for key in keys}
    if "chunk_mode" in recipe["reconstruction"]:
        settings["reconstruction"]["chunk_mode"] = recipe["reconstruction"]["chunk_mode"]
    return json.dumps(settings, indent=2, allow_nan=False) + "\n"


def load_tomography_settings(path):
    from neutron_imaging_tools.workflow import default_recipe, validate_recipe

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Choose tomography processing settings exported from File → Export processing settings.")
    if set(data) != {"schema", "preparation", *_FIELDS} or not isinstance(data["preparation"], dict):
        raise ValueError("Invalid tomography settings file.")
    recipe = default_recipe()
    if not recipe["preparation"].keys() <= data["preparation"].keys():
        raise ValueError("Incomplete preprocessing settings.")
    recipe["preparation"] = data["preparation"]
    for section, keys in _FIELDS.items():
        optional = {"chunk_mode"} if section == "reconstruction" else set()
        if (not isinstance(data[section], dict) or not set(keys) <= set(data[section])
                or set(data[section]) - set(keys) - optional):
            raise ValueError(f"Invalid {section} settings.")
        recipe[section].update(data[section])
    # Validate method choices without requesting a new center measurement.
    recipe["geometry"]["center"] = 0.0
    validated = validate_recipe(recipe)
    data["preparation"] = validated["preparation"]
    if "chunk_mode" not in validated["reconstruction"]:
        data["reconstruction"].pop("chunk_mode", None)
    return data
