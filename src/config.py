import tomllib
from src.config_models import Config


def load_all_configs(config_files: list[str]) -> Config:
    """Load and merge multiple configuration files, with later files overriding earlier ones."""
    merged_data = {}
    
    for config_file in config_files:
        with open(config_file, "rb") as f:
            config_data = tomllib.load(f)
        # Merge the current file's data into the merged_data
        # Later files override earlier ones
        merged_data.update(config_data)
    
    # Validate the merged data against the Config model
    return Config.model_validate(merged_data)
