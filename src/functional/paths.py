# %%
import os
from dotenv import load_dotenv
from pathlib import Path


def var_is_set(var):
    return var in os.environ.keys()


def get_environment_variable(var, optional=False):
    load_dotenv()
    if not var_is_set(var):
        if optional:
            return None
        raise ValueError(f"Missing required environment variable {var}.")

    path = os.environ[var]
    os.makedirs(path, exist_ok=True)
    return path


def get_environment_variables(var, optional=False):
    load_dotenv()
    if not var_is_set(var):
        if optional:
            return []
        raise ValueError(f"Missing required environment variable {var}.")

    paths = os.environ[var].split(":")
    for path in paths:
        os.makedirs(path, exist_ok=True)
    return paths


def get_data_path():
    return get_environment_variable("ASPARAGUS_DATA")


def get_models_path():
    return get_environment_variable("ASPARAGUS_MODELS")


def get_results_path():
    return get_environment_variable("ASPARAGUS_RESULTS")


def get_config_path():
    return get_environment_variable("ASPARAGUS_CONFIGS")


def get_source_labels_path():
    return get_environment_variable("ASPARAGUS_RAW_LABELS")


def get_additional_pretrain_config_path(optional=False):
    return get_environment_variables("ASPARAGUS_PRETRAIN_CONFIGS", optional=optional)


def get_additional_train_config_path(optional=False):
    return get_environment_variables("ASPARAGUS_TRAIN_CONFIGS", optional=optional)


def get_additional_finetune_config_path(optional=False):
    return get_environment_variables("ASPARAGUS_FINETUNE_CONFIGS", optional=optional)


def get_repo_root():
    """The checkout this package was imported from.

    ``paths.py`` sits two levels below the repository root, and that stays true after the source
    root is renamed, so the arithmetic does not need revisiting.

    This resolves a *source checkout*, not an installed distribution. Callers that need a
    repository file must therefore fail loudly when it is absent rather than silently degrading.
    """
    return Path(__file__).resolve().parents[2]
