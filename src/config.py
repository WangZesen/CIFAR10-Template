import tomllib
from src.config_models import Config
from typing import List


def merge_dicts_recursive(d1, d2):
    """
    Recursively merges two dictionaries.
    Values from d2 take precedence when keys overlap.
    
    Args:
        d1 (dict): The first dictionary.
        d2 (dict): The second dictionary (overrides d1 on conflicts).
    
    Returns:
        dict: A new merged dictionary.
    """
    merged = dict(d1)  # Make a shallow copy to avoid mutating the original

    for key, value in d2.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            # Recursively merge nested dictionaries
            merged[key] = merge_dicts_recursive(merged[key], value)
        else:
            # Override or add the value from d2
            merged[key] = value
    
    return merged


def load_all_configs(config_files: List[str]) -> Config:
    """Load and merge multiple configuration files, with later files overriding earlier ones."""
    merged_data = {}
    
    for config_file in config_files:
        with open(config_file, "rb") as f:
            config_data = tomllib.load(f)
        # Merge the current file's data into the merged_data
        # Later files override earlier ones
        merged_data = merge_dicts_recursive(merged_data, config_data)

    # Validate the merged data against the Config model
    return Config.model_validate(merged_data)
