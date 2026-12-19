"""Packaged scientific parameters and operational defaults."""
import json
from importlib.resources import files


def packaged_json(name):
    return json.loads(files("factorial_readouts").joinpath("protocols", name).read_text(encoding="utf-8"))


def development_config():
    return packaged_json("development.json")


def confirmation_config():
    return packaged_json("confirmation.json")
